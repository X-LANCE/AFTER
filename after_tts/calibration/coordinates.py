"""Fractional unit coordinates and their inverse audio clock."""

import torch


def states_to_anchors(states, owner):
    """Map Viterbi states to continuous text coordinates.

    Shared tokens retain their fractional unit ownership. Unowned punctuation
    and EOS inherit the preceding owned coordinate (leading tokens use first).
    """
    mass = owner.sum(0)
    valid = mass > 0
    if not bool(valid.any()):
        raise ValueError("No text unit owns any HMM token")
    units = torch.arange(owner.shape[0], device=owner.device, dtype=owner.dtype)
    coords = 2 * (owner * units[:, None]).sum(0) / mass.clamp_min(1e-8) + 1.5
    indices = torch.arange(owner.shape[1], device=owner.device)
    previous = torch.where(valid, indices, -1).cummax(0).values
    previous = previous.clamp_min(int(indices[valid][0]))
    coords = coords[previous]
    return coords[states]


def crossing_time(before, after, boundary, start, end):
    fraction = (boundary - before) / max(after - before, 1e-12)
    return start + fraction * (end - start)
