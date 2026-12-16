"""Single-query split-K attention for controlled layers with fixed text support."""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl


@triton.jit
def _partition(
    Q,
    K,
    V,
    Length,
    Mapping,
    KeyMap,
    Bias,
    Part,
    QH: tl.constexpr,
    KH,
    KT: tl.constexpr,
    VH,
    VT: tl.constexpr,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    BS: tl.constexpr,
    NP: tl.constexpr,
    T: tl.constexpr,
    SCALE: tl.constexpr,
    CAPACITY,
):
    row = tl.program_id(0)
    block = tl.program_id(1)
    pos = block * BS + tl.arange(0, BS)
    d = tl.arange(0, D)
    valid = (pos < CAPACITY) & (pos < tl.load(Length))
    h = row
    base = Part + (row * NP + block) * (D + 1)
    if block * BS < tl.load(Length):
        q = tl.load(Q + h * QH + d).to(tl.float32)
        k = tl.load(K + (h // GROUP) * KH + pos[:, None] * KT + d[None, :], valid[:, None], 0.0).to(
            tl.float32
        )
        score = tl.sum(q[None, :] * k, 1) * SCALE
        ch = tl.load(Mapping + h)
        if ch >= 0:
            col = tl.load(KeyMap + pos, valid, -1)
            score += tl.load(Bias + ch * T + col, col >= 0, 0.0)
        score = tl.where(valid, score, -float("inf"))
        m = tl.max(score, 0)
        p = tl.exp(score - m)
        z = tl.sum(p, 0)
        v = tl.load(V + (h // GROUP) * VH + pos[:, None] * VT + d[None, :], valid[:, None], 0.0).to(
            tl.float32
        )
        value = tl.sum(v * p[:, None], 0) / z
        tl.store(base + d, value)
        tl.store(base + D, m + tl.log(z))
    else:
        tl.store(base + d, 0.0)
        tl.store(base + D, -float("inf"))


@triton.jit
def _merge(
    Part,
    O,
    D: tl.constexpr,
    NP: tl.constexpr,
    BP: tl.constexpr,
    OH: tl.constexpr,
):
    row = tl.program_id(0)
    p = tl.arange(0, BP)
    d = tl.arange(0, D)
    base = Part + row * NP * (D + 1)
    lse = tl.load(base + p * (D + 1) + D, p < NP, -float("inf"))
    maximum = tl.max(lse, 0)
    weights = tl.exp(lse - maximum)
    total = tl.sum(weights, 0)
    value = tl.load(base + p[:, None] * (D + 1) + d[None, :], p[:, None] < NP, 0.0)
    h = row
    tl.store(O + h * OH + d, tl.sum(weights[:, None] * value, 0) / total)


@triton.jit
def _text_logits(
    Q,
    K,
    Keys,
    Head,
    Out,
    QH: tl.constexpr,
    KH,
    KT: tl.constexpr,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    T: tl.constexpr,
    BS: tl.constexpr,
    SCALE: tl.constexpr,
):
    row = tl.program_id(0)
    h = tl.load(Head + row)
    t = tl.program_id(1) * BS + tl.arange(0, BS)
    d = tl.arange(0, D)
    pos = tl.load(Keys + t, t < T, 0)
    q = tl.load(Q + h * QH + d).to(tl.float32)
    k = tl.load(K + (h // GROUP) * KH + pos[:, None] * KT + d[None, :], (t < T)[:, None], 0.0).to(
        tl.float32
    )
    tl.store(Out + row * T + t, tl.sum(k * q[None, :], 1) * SCALE, t < T)


@dataclass
class Layer:
    heads: torch.Tensor
    head_map: torch.Tensor
    transition: torch.Tensor
    frontier: torch.Tensor
    state: torch.Tensor
    compact: object = None


class LongDecode:
    """Use dense prefill scores to initialize per-layer decode frontiers."""

    def __init__(self, owner, text_keys, valid_length, capacity):
        from .compact_reference import CompactReference

        if valid_length.numel() != 1 or valid_length.dtype not in (torch.int32, torch.int64):
            raise ValueError("valid_length must be one integer on the execution device")
        self.owner = owner
        self.length = valid_length
        self.capacity = capacity
        self.block = 64
        if capacity < 1 or capacity > 65536:
            raise ValueError("supported physical KV capacity is 1 to 65536")
        if not isinstance(text_keys, (tuple, list, range)):
            text_keys = tuple(text_keys)
        if any(not isinstance(i, int) for i in text_keys):
            raise ValueError("text_keys must be ordered, host integer positions")
        device = valid_length.device
        self.layers = {}
        self.keys = torch.tensor(tuple(text_keys), device=device, dtype=torch.int32)
        self.t = self.keys.numel()
        if (
            self.t == 0
            or len(set(text_keys)) != self.t
            or min(text_keys) < 0
            or max(text_keys) >= capacity
        ):
            raise ValueError("invalid fixed visible text coordinates")
        self.key_map = torch.full((capacity,), -1, device=device, dtype=torch.int32)
        self.key_map[self.keys.long()] = torch.arange(self.t, device=device, dtype=torch.int32)
        cfg = owner.config
        if not 0 < cfg.strength < 1:
            raise ValueError(f"unsupported policy {cfg}")
        for li, hi in owner.selected_by_layer.items():
            flat = hi + li * owner.heads_per_layer
            compact = CompactReference(owner.model, flat, self.t)
            compact.mean = compact.mean.contiguous()
            hmap = torch.full((owner.heads_per_layer,), -1, device=device, dtype=torch.int32)
            hmap[hi] = torch.arange(hi.numel(), device=device, dtype=torch.int32)
            frontier = torch.full((len(hi), self.t), -torch.inf, device=device, dtype=torch.float32)
            state = torch.zeros_like(hi)
            self.layers[li] = Layer(
                hi,
                hmap,
                owner.transition_probabilities.index_select(0, flat).log(),
                frontier,
                state,
                compact,
            )

    def import_frontier(self):
        """Called after native prompt state publication, outside the decode graph."""
        for li, b in self.layers.items():
            b.frontier.copy_(self.owner._batched_scores[li])
            b.state.copy_(self.owner._batched_states[li])

    def validate_prefix(self, request):
        """Audit a concrete sample before capture; static-cache users must establish this invariant for replays.

        Missing/scalar neutral masks use the supplied valid length as visibility.
        Non-scalar SDK masks must be neutral on exactly that prefix, for every query head.
        """
        n = int(self.length.item())
        if not 1 <= n <= self.capacity or int(self.keys.max().item()) >= n:
            raise ValueError("text keys must be visible and valid length in [1,capacity]")
        mask = getattr(request, "mask", None)
        if mask is None:
            return
        if mask.numel() == 1 and bool((mask if mask.dtype == torch.bool else mask == 0).all()):
            return
        expected = torch.arange(self.capacity, device=mask.device) < n
        if mask.dtype == torch.bool:
            matches = mask == expected
        elif mask.is_floating_point():
            hidden = torch.isneginf(mask) | (mask <= torch.finfo(mask.dtype).min)
            matches = torch.where(expected, mask == 0, hidden)
        else:
            raise ValueError("unsupported mask dtype")
        if not bool(matches.all()):
            raise ValueError(
                "non-prefix visibility or nonzero attention bias requires the native backend"
            )

    @staticmethod
    def _validate_layout(q, k, v):
        if not (
            q.ndim == k.ndim == v.ndim == 4
            and q.shape[0] == 1
            and q.shape[2] == 1
            and k.shape == v.shape
            and k.shape[0] == 1
            and q.shape[1] % k.shape[1] == 0
            and q.shape[-1] == k.shape[-1]
            and q.shape[-1] in (64, 128)
            and q.stride(-1) == k.stride(-1) == v.stride(-1) == 1
            and q.dtype == k.dtype == v.dtype
            and q.device == k.device == v.device
            and q.dtype in (torch.bfloat16, torch.float16, torch.float32)
        ):
            raise ValueError("unsupported B,H,Q,D or KV strides")

    def _attention(self, q, k, v, scale, b, bias):
        rows, dim = q.shape[1], q.shape[-1]
        g = rows // k.shape[1]
        block = self.block
        tiles = triton.cdiv(self.capacity, block)
        parts = torch.empty((rows, tiles, dim + 1), device=q.device, dtype=torch.float32)
        out = torch.empty_like(q)
        _partition[(rows, tiles)](
            q,
            k,
            v,
            self.length,
            b.head_map,
            self.key_map,
            bias,
            parts,
            q.stride(1),
            k.stride(1),
            k.stride(2),
            v.stride(1),
            v.stride(2),
            g,
            dim,
            self.block,
            tiles,
            self.t,
            scale,
            self.capacity,
        )
        _merge[(rows,)](
            parts,
            out,
            dim,
            tiles,
            triton.next_power_of_2(tiles),
            out.stride(1),
        )
        return out

    def __call__(self, request, *, layer_index, **coordinates):
        q, k, v = request.query, request.key, request.value
        self._validate_layout(q, k, v)
        self.validate_prefix(request)
        if k.shape[2] != self.capacity or request.dropout:
            raise ValueError("cache shape or dropout differs from prepared inference")
        if q.device != self.length.device or (
            self.owner is not None and q.shape[1] != self.owner.heads_per_layer
        ):
            raise ValueError("query device or number of heads differs from prepared controller")
        b = self.layers[layer_index]
        g = q.shape[1] // k.shape[1]
        h = b.heads.numel()
        d = q.shape[-1]
        tiles = triton.cdiv(self.t, self.block)
        logits = torch.empty((h, self.t), device=q.device, dtype=torch.float32)
        _text_logits[(h, tiles)](
            q,
            k,
            self.keys,
            b.heads,
            logits,
            q.stride(1),
            k.stride(1),
            k.stride(2),
            g,
            d,
            self.t,
            self.block,
            request.scale,
        )
        from .compact_control import control

        bias = control(logits, b, self.owner.config)
        return {"output": self._attention(q, k, v, request.scale, b, bias)}
