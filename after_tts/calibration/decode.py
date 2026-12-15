"""Invert scalar positions, then finalize unresolved tail boundaries at real EOS."""

import torch

from .coordinates import crossing_time


def decode(v, ends, n, lookahead):
    """Interpolate observed crossings and place any missing tail at the real audio end."""
    v = v.detach().cpu().double()
    if v.ndim != 1 or len(v) != len(ends) or n < 0 or lookahead < 0:
        raise ValueError("invalid position/clock shape or decoder configuration")
    if n and not len(v):
        raise ValueError("cannot finalize text without a real audio step")
    if not torch.isfinite(v).all() or bool((v[1:] < v[:-1]).any()):
        raise ValueError("positions must be finite and nondecreasing")
    times = torch.tensor([0.0, *ends], dtype=torch.float64)
    if not torch.isfinite(times).all() or bool((times[1:] < times[:-1]).any()):
        raise ValueError("audio clock must be finite and nondecreasing")
    pos = torch.cat((torch.zeros(1, dtype=torch.float64), v))
    out = []
    audio_end = float(times[-1])
    for k in range(1, 2 * n + 1):
        hits = torch.nonzero(pos >= k).flatten()
        if not len(hits):
            out.append((audio_end, audio_end))
            continue
        j = int(hits[0])
        assert j > 0
        out.append(
            (
                crossing_time(
                    float(pos[j - 1]), float(pos[j]), k, float(times[j - 1]), float(times[j])
                ),
                float(times[min(j + lookahead, len(times) - 1)]),
            )
        )
    return [out[2 * i : 2 * i + 2] for i in range(n)]
