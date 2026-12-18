"""Decode-time soft mask and reference update over the current visible text."""

import math
from dataclasses import dataclass

import torch

from ..attention_modeling.prefix import advance, reverse_kl


@dataclass(frozen=True)
class Parameters:
    strength: float
    tau: float

    def __post_init__(self):
        if (
            not all(type(x) in (float, int) and math.isfinite(x) for x in (self.strength, self.tau))
            or not 0 <= self.strength <= 1
            or not 0 < self.tau <= 1
        ):
            raise ValueError("Require 0 <= strength <= 1 and 0 < tau <= 1")


def soft_mask(logits, log_q, parameters):
    relative = (log_q - log_q.amax(-1, keepdim=True)).exp()
    weight = (1 - parameters.strength) + parameters.strength * (
        relative / parameters.tau
    ).clamp_max(1)
    bias = weight.log()
    normalizer = (logits + bias).logsumexp(-1, keepdim=True)
    if not torch.isfinite(normalizer).all():
        raise ValueError("No mass remains on the visible text")
    return bias + (logits.logsumexp(-1, keepdim=True) - normalizer)


class Controller:
    def __init__(self, hmm, *, heads, strength=0.99, tau=0.01):
        self.config = Parameters(strength, tau)
        self.model = hmm.model
        self.transition_probabilities = hmm.transitions
        self.heads_per_layer = hmm.layout["heads_per_layer"]
        selected = {}
        for flat in hmm.indices(heads):
            layer, head = divmod(flat, self.heads_per_layer)
            selected.setdefault(layer, []).append(head)
        self.selected_by_layer = {
            layer: torch.tensor(order, device=hmm.transitions.device)
            for layer, order in selected.items()
        }
        self.efficient = False
        self.reset()

    def reset(self):
        self._batched_scores = {}
        self._batched_states = {}
        self.decode_kernel = None
        self._density = {}
        self._support = None

    def _log_q(self, layer, flat, length):
        if self._support != length:
            self._density.clear()
            self._support = length
        if layer not in self._density:
            self._density[layer] = self.model.log_probabilities(length, head_indices=flat).float()
        return self._density[layer]

    @torch.no_grad()
    def track_rows(self, layer_index, observation_logits, last_state=None):
        """Advance once per row and retain the raw endpoint before any prompt constraint."""
        flat = layer_index * self.heads_per_layer + self.selected_by_layer[layer_index]
        transitions = self.transition_probabilities[flat]
        scores = self._batched_scores.get(layer_index)
        path = []
        for row in observation_logits:
            a = row.float().softmax(-1)
            q = self._log_q(layer_index, flat, a.shape[-1])
            scores, ptr = advance(scores, reverse_kl(a / a.sum(-1, keepdim=True), q), transitions)
            path.append(ptr)
        endpoint = state = scores.argmax(-1)
        if last_state is not None:
            state = torch.as_tensor(last_state, device=flat.device, dtype=torch.long).expand_as(
                flat
            )
            if not ((state >= 0) & (state < scores.shape[1])).all():
                raise ValueError("Prompt terminal state outside visible text")
            chosen = scores.gather(1, state[:, None])
            if not torch.isfinite(chosen).all():
                raise ValueError("Unreachable prompt terminal state")
            scores = torch.full_like(scores, -torch.inf).scatter_(1, state[:, None], chosen)
        self._batched_scores[layer_index] = scores
        self._batched_states[layer_index] = state
        return endpoint, path

    @torch.no_grad()
    def control_rows_with_bias(
        self, *, layer_index, observation_logits, controlled, last_state=None
    ):
        """Rows are [selected head, visible key] in the configured order for this layer."""
        _, path = self.track_rows(layer_index, observation_logits, last_state)
        state = self._batched_states[layer_index]
        flat = layer_index * self.heads_per_layer + self.selected_by_layer[layer_index]
        results = []
        for ptr, row, apply in reversed(
            list(zip(path, observation_logits, controlled, strict=True))
        ):
            if apply and self.config.strength:
                q = self._log_q(layer_index, flat, row.shape[-1])
                selected = q[torch.arange(len(flat), device=flat.device), state]
                bias = soft_mask(row.float(), selected, self.config)
            else:
                bias = torch.zeros_like(row)
            results.append(bias)
            state = state - ptr.gather(1, state[:, None]).squeeze(1)
        return results[::-1]
