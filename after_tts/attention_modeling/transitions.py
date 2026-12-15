"""Resolve learned transitions or a shared override for this model layout."""

import torch


def resolve_transition_probabilities(fitted, probabilities):
    values = fitted.detach().double()
    if probabilities is not None:
        shared = torch.as_tensor(probabilities, device=fitted.device, dtype=torch.float64)
        if (
            shared.shape != (fitted.shape[1],)
            or not (shared > 0).all()
            or not torch.isfinite(shared).all()
        ):
            raise ValueError("Expected one positive probability per allowed advance")
        values = shared.expand_as(values)
    return (values / values.sum(-1, keepdim=True)).float()
