"""Eager implementation of the shared attention tensor contract."""

import torch
from torch.nn import functional as F

from .attention import apply_bias, validate_bias, validate_selection


class EagerBackend:
    def __call__(self, request):
        return self.prepare(request).compute(bias=None)

    def prepare(self, request):
        request.validate()
        return EagerAttention(request)


class EagerAttention:
    def __init__(self, request):
        self.request = request
        groups = request.query.shape[1] // request.key.shape[1]
        key = request.key.repeat_interleave(groups, dim=1)
        self.value = request.value.repeat_interleave(groups, dim=1)
        with torch.autocast(device_type=request.query.device.type, enabled=False):
            self.logits = request.query.float() @ key.float().transpose(-1, -2) * request.scale
        self.logits = self.logits + request.additive_mask

    def conditional_logits(self, selection):
        validate_selection(self.request, selection)
        rows = self.logits[selection.batch].index_select(0, selection.heads)
        return rows.index_select(1, selection.queries).index_select(2, selection.keys)

    def compute(self, *, bias):
        if bias is not None:
            validate_bias(self.request, bias)
        logits = apply_bias(self.logits, bias)
        blocked = torch.isneginf(logits).all(dim=-1, keepdim=True)
        weights = logits.masked_fill(blocked, 0).softmax(dim=-1).masked_fill(blocked, 0)
        probabilities = F.dropout(weights.to(self.value.dtype), p=self.request.dropout)
        return {"output": probabilities @ self.value, "attention_weights": weights}
