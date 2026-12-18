import json
from pathlib import Path

import torch

from .gmm import GaussianMixtureParameters, text_distribution
from .hmm import forward_backward, viterbi_path
from .transitions import resolve_transition_probabilities


class GMMHMM:
    @classmethod
    def load(cls, path, *, device="cpu"):
        return cls(json.loads(Path(path).read_text()), device=device)

    def __init__(self, fit, *, device="cpu"):
        self.parameters = p = fit["parameters"]
        self.layout = layout = fit["layout"]
        self.sigma_floor = fit["sigma_floor"]
        validate_layout(layout)
        self.model = GaussianMixtureParameters.from_export(
            p,
            heads=layout["num_layers"] * layout["heads_per_layer"],
            sigma_floor=self.sigma_floor,
            device=device,
        )
        self.advance = self.model.max_state_advance
        self.transitions = resolve_transition_probabilities(
            self.model.transition_probabilities,
            probabilities=fit["inference_transition"],
        )

    def indices(self, heads):
        return head_indices(self.layout, heads)

    def emissions(self, attention, *, visible=None):
        """Score attention weights conditioned on the visible text at each frame."""
        if visible is not None:
            keys = torch.arange(attention.shape[-1], device=attention.device)
            attention = attention.masked_fill(keys >= visible.to(attention.device)[:, None], 0)
        return self.model.emissions(
            text_distribution(attention), objective="reverse_kl", visible_key_lengths=visible
        )

    def viterbi(self, emissions, *, last_state="argmax"):
        return viterbi_path(
            emissions, self.transitions, max_state_advance=self.advance, last_state=last_state
        )

    def forward_backward(self, emissions, *, last_state="any"):
        return forward_backward(
            emissions, self.transitions, max_state_advance=self.advance, last_state=last_state
        )

    def tracker(self, *, heads):
        from .prefix import Tracker

        return Tracker(self, self.indices(heads))


def validate_layout(layout):
    """Require explicit 1-based layer-major head coordinates."""
    for key in ("num_layers", "heads_per_layer"):
        if type(layout.get(key)) is not int or layout[key] <= 0:
            raise ValueError(f"{key}: positive integer required")
    if (
        layout.get("order") != "layer_major"
        or type(layout.get("index_base")) is not int
        or layout["index_base"] != 1
    ):
        raise ValueError("Layout requires layer_major order and 1-based coordinates")


def head_indices(layout, heads):
    if not isinstance(heads, (list, tuple)) or not heads:
        raise ValueError("Explicit layer/head pairs required")
    indices = []
    for head in heads:
        if (
            not isinstance(head, (list, tuple))
            or len(head) != 2
            or any(type(value) is not int for value in head)
            or not 1 <= head[0] <= layout["num_layers"]
            or not 1 <= head[1] <= layout["heads_per_layer"]
        ):
            raise ValueError("Head is outside the explicit HMM layout")
        indices.append((head[0] - 1) * layout["heads_per_layer"] + head[1] - 1)
    if len(indices) != len(set(indices)):
        raise ValueError("Heads must be unique")
    return indices
