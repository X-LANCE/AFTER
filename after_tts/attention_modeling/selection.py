"""Filter moving peaks and rank by mean held-out squared Hellinger distance."""

import math


def select_heads(hmm, h2, *, top_k=None, minimum_mass=0.8, maximum_variance=16.5):
    model = hmm.model
    if len(h2) != model.num_heads:
        raise ValueError("One held-out H² score per head required")
    mass = model.weights[:, 0].tolist()
    variance = ((model.sigma0_left.square() + model.sigma0_right.square()) / 2).tolist()
    ranked = []
    for index, score in enumerate(h2):
        if not math.isfinite(score) or score < 0:
            raise ValueError("Invalid H² score")
        if mass[index] >= minimum_mass and variance[index] <= maximum_variance:
            ranked.append((float(score), variance[index], -mass[index], index))
    if top_k is not None and not 0 < top_k <= len(ranked):
        raise ValueError("Insufficient eligible heads")
    width = hmm.layout["heads_per_layer"]
    return [(i // width + 1, i % width + 1) for *_, i in sorted(ranked)[:top_k]]
