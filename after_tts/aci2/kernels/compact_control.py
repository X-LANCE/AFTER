"""Reverse-KL decoding with immutable compact Gaussian references.

Each block extends a disjoint set of states from a read-only old frontier.
One final program per head chooses the first maximizing state, publishes the
new frontier and writes text-only bias.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _observe(
    Logits, Stationary, LogWork, Stats, T: tl.constexpr, BT: tl.constexpr, FLOOR: tl.constexpr
):
    h = tl.program_id(0)
    t = tl.arange(0, BT)
    x = tl.load(Logits + h * T + t, t < T, -float("inf"))
    mx = tl.max(x, 0)
    w = tl.exp(x - mx)
    total = tl.sum(w, 0)
    p = w / total
    score = tl.where(t < T, tl.maximum(p, FLOOR), 0.0)
    u = tl.where(t < T, tl.log(tl.maximum(score / tl.sum(score, 0), 1.17549435e-38)), 0.0)
    stationary = tl.load(Stationary + h * T + t, t < T, 0.0)
    tl.store(LogWork + h * T + t, u, t < T)
    tl.store(Stats + h, tl.sum(stationary * u, 0))
    tl.store(Stats + tl.num_programs(0) + h, mx + tl.log(total))


@triton.jit
def _advance(
    LogWork,
    Stats,
    Moving,
    Starts,
    Entropy,
    Transitions,
    Old,
    New,
    T: tl.constexpr,
    W: tl.constexpr,
    BW: tl.constexpr,
    M: tl.constexpr,
    BS: tl.constexpr,
):
    h = tl.program_id(0)
    s = tl.program_id(1) * BS + tl.arange(0, BS)
    w = tl.arange(0, BW)
    start = tl.load(Starts + h * T + s, s < T, 0).to(tl.int32)
    valid = (s < T)[:, None] & (w < W)[None, :]
    obs = tl.load(LogWork + h * T + start[:, None] + w[None, :], valid, 0.0)
    q = tl.load(Moving + (h * T + s[:, None]) * W + w[None, :], valid, 0.0)
    e = tl.load(Stats + h) + tl.sum(q * obs, 1) - tl.load(Entropy + h * T + s, s < T, 0.0)
    best = tl.load(Old + h * T + s, s < T, -float("inf")) + tl.load(Transitions + h * (M + 1))
    for j in tl.static_range(1, M + 1):
        prev = tl.load(Old + h * T + s - j, (s >= j) & (s < T), -float("inf")) + tl.load(
            Transitions + h * (M + 1) + j
        )
        best = tl.maximum(best, prev)
    tl.store(New + h * T + s, best + e, s < T)


@triton.jit
def _select(
    New,
    Old,
    State,
    Logits,
    TextLse,
    FixedLog,
    Mean,
    Left,
    Right,
    MovingScale,
    Adjustment,
    T: tl.constexpr,
    BT: tl.constexpr,
    STRENGTH: tl.constexpr,
    TAU: tl.constexpr,
):
    h = tl.program_id(0)
    t = tl.arange(0, BT)
    valid = t < T
    score = tl.load(New + h * T + t, valid, -float("inf"))
    proposed = tl.min(tl.where(valid & (score == tl.max(score, 0)), t, 2147483647), 0)
    state = proposed
    tl.store(Old + h * T + t, score, valid)
    tl.store(State + h, state)
    mu = tl.load(Mean + h * T + state)
    offset = t.to(tl.float32) - mu
    sigma = tl.where(offset < 0, tl.load(Left + h), tl.load(Right + h))
    factor = offset / sigma
    moving = -0.5 * factor * factor + tl.load(MovingScale + h * T + state)
    fixed = tl.load(FixedLog + h * T + t, valid, -float("inf"))
    large = tl.maximum(fixed, moving)
    density = large + tl.log(1.0 + tl.exp(-tl.abs(fixed - moving)))
    density = tl.where(valid, density, -float("inf"))
    relative = tl.exp(density - tl.max(density, 0))
    mult = 1.0 - STRENGTH + STRENGTH * tl.minimum(relative / TAU, 1.0)
    x = tl.load(Logits + h * T + t, valid, -float("inf"))
    raw = tl.exp(x - tl.load(TextLse + h))
    norm = tl.sum(raw * mult, 0)
    result = tl.log(mult) - tl.log(norm)
    tl.store(Adjustment + h * T + t, result, valid)


def control(logits, layer, config):
    h, t = logits.shape
    ref = layer.compact
    logwork = torch.empty_like(logits)
    stats = torch.empty((2, h), device=logits.device, dtype=torch.float32)
    next_scores = torch.empty_like(layer.frontier)
    adjustment = torch.empty_like(logits)
    bt = triton.next_power_of_2(t)
    w = ref.width
    _observe[(h,)](
        logits,
        ref.stationary,
        logwork,
        stats,
        t,
        bt,
        1e-6,
        num_warps=4,
        enable_fp_fusion=False,
    )
    _advance[(h, triton.cdiv(t, 8))](
        logwork,
        stats,
        ref.moving,
        ref.starts,
        ref.q_log_q,
        layer.transition,
        layer.frontier,
        next_scores,
        t,
        w,
        triton.next_power_of_2(w),
        layer.transition.shape[-1] - 1,
        8,
        num_warps=4,
        enable_fp_fusion=False,
    )
    z = stats[1]
    _select[(h,)](
        next_scores,
        layer.frontier,
        layer.state,
        logits,
        z,
        ref.fixed_log,
        ref.mean,
        ref.left,
        ref.right,
        ref.log_moving_scale,
        adjustment,
        t,
        bt,
        config.strength,
        config.tau,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return adjustment
