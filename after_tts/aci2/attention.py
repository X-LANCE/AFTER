"""Tensor contracts for attention and per-call reusable computation."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

import torch
from torch import Tensor
from typing_extensions import NotRequired, TypedDict

if TYPE_CHECKING:
    from .control import Controller


@dataclass(frozen=True)
class AttentionSelection:
    """Ordered indices in one batch element; key order defines the logical alignment axis."""

    heads: Tensor
    queries: Tensor
    keys: Tensor
    batch: int = 0


@dataclass(frozen=True)
class IndexedBias:
    """Additive logits at selected coordinates, preserving visibility masks."""

    selection: AttentionSelection
    values: Tensor  # [selected head, selected query, selected key]


@dataclass(frozen=True)
class AttentionRequest:
    """Post-position-encoding tensors with SDK visibility and bottom-right causal semantics."""

    query: Tensor
    key: Tensor
    value: Tensor
    scale: float
    mask: Tensor | None = None  # boolean True means visible, or additive logits
    dropout: float = 0.0
    is_causal: bool = False

    def validate(self) -> None:
        q, k, v = self.query, self.key, self.value
        if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
            raise ValueError("attention expects [B,H,Q/K,D] tensors")
        if min(*q.shape, *k.shape, *v.shape) <= 0:
            raise ValueError("attention dimensions must be positive")
        if q.shape[0] != k.shape[0] or k.shape[:3] != v.shape[:3]:
            raise ValueError("attention batch and KV dimensions must agree")
        if q.shape[-1] != k.shape[-1] or q.shape[1] % k.shape[1]:
            raise ValueError("attention requires matching QK width and integral GQA groups")
        if not (q.device == k.device == v.device and q.dtype == k.dtype == v.dtype):
            raise ValueError("Q/K/V require one device and dtype")
        if not q.is_floating_point() or not 0 <= self.dropout < 1:
            raise ValueError("attention requires floating tensors and dropout in [0,1)")
        if not math.isfinite(self.scale):
            raise ValueError("attention scale must be finite")

    @cached_property
    def additive_mask(self) -> Tensor:
        """Normalize immutable request visibility once for both computation roles."""
        mask = visibility(self)
        if self.is_causal:
            nq, nk = self.query.shape[2], self.key.shape[2]
            visible = torch.arange(nk, device=mask.device) <= (
                torch.arange(nq, device=mask.device)[:, None] + nk - nq
            )
            mask = mask.masked_fill(~visible, -torch.inf)
        return mask


class AttentionResult(TypedDict):
    output: Tensor
    attention_weights: NotRequired[Tensor]


def select_output_rows(
    request: AttentionRequest, selection: AttentionSelection
) -> AttentionRequest:
    """Gather output rows, retaining every key and original GQA/visibility coordinates."""
    validate_selection(request, selection)
    s = selection
    groups = request.query.shape[1] // request.key.shape[1]
    mask = None
    if request.mask is not None:
        mask = (
            request.additive_mask[s.batch].index_select(1, s.queries).index_select(0, s.heads)[None]
        )
    elif request.is_causal:
        nq, nk = request.query.shape[2], request.key.shape[2]
        visible = torch.arange(nk, device=s.queries.device) <= s.queries[:, None] + nk - nq
        mask = visible[None, None]
    return AttentionRequest(
        query=request.query[s.batch].index_select(0, s.heads).index_select(1, s.queries)[None],
        key=request.key[s.batch].index_select(0, s.heads // groups)[None],
        value=request.value[s.batch].index_select(0, s.heads // groups)[None],
        scale=request.scale,
        mask=mask,
        dropout=request.dropout,
    )


def validate_selection(request: AttentionRequest, selection: AttentionSelection) -> None:
    if not 0 <= selection.batch < request.query.shape[0]:
        raise ValueError("selected batch is out of bounds")
    for indices in (selection.heads, selection.queries, selection.keys):
        if indices.ndim != 1 or indices.numel() == 0 or indices.dtype != torch.long:
            raise ValueError("selection requires nonempty one-dimensional int64 indices")
        if indices.device != request.query.device:
            raise ValueError("selection and attention must use one device")


def validate_bias(request: AttentionRequest, bias: IndexedBias) -> None:
    validate_selection(request, bias.selection)
    s = bias.selection
    if bias.values.shape != (s.heads.numel(), s.queries.numel(), s.keys.numel()):
        raise ValueError("indexed bias must have shape [selected H,Q,K]")
    if bias.values.device != request.query.device or not bias.values.is_floating_point():
        raise ValueError("indexed bias requires floating values on the attention device")


def visibility(request: AttentionRequest) -> Tensor:
    q, k = request.query, request.key
    shape = (q.shape[0], q.shape[1], q.shape[2], k.shape[2])
    mask = request.mask
    if mask is None:
        return torch.zeros((), device=q.device, dtype=torch.float32).expand(shape)
    if mask.device != q.device:
        raise ValueError("mask and attention must use one device")
    if mask.dtype == torch.bool:
        mask = torch.zeros_like(mask, dtype=torch.float32).masked_fill(~mask, -torch.inf)
    elif mask.is_floating_point():
        blocked = torch.isneginf(mask) | (mask <= torch.finfo(mask.dtype).min)
        mask = mask.float().masked_fill(blocked, -torch.inf)
    else:
        raise ValueError("attention mask must be boolean or floating point")
    return torch.broadcast_to(mask, shape)


def apply_bias(logits: Tensor, bias: IndexedBias | None) -> Tensor:
    if bias is None:
        return logits
    result = logits.clone()
    s = bias.selection
    result[s.batch, s.heads[:, None, None], s.queries[None, :, None], s.keys[None, None, :]] += (
        bias.values.to(result.dtype)
    )
    return result


def selected_logits(request: AttentionRequest, selection: AttentionSelection) -> Tensor:
    validate_selection(request, selection)
    q, k = request.query, request.key
    groups = q.shape[1] // k.shape[1]
    query = q[selection.batch].index_select(0, selection.heads).index_select(1, selection.queries)
    key = (
        k[selection.batch]
        .index_select(0, selection.heads // groups)
        .index_select(1, selection.keys)
    )
    with torch.autocast(device_type=query.device.type, enabled=False):
        logits = query.float() @ key.float().transpose(-1, -2) * request.scale
    if request.mask is not None:
        mask = request.additive_mask[selection.batch]
        logits = logits + mask.index_select(1, selection.queries).index_select(
            0, selection.heads
        ).index_select(2, selection.keys)
    elif request.is_causal:
        visible = selection.keys <= selection.queries[:, None] + k.shape[2] - q.shape[2]
        logits = logits.masked_fill(~visible, -torch.inf)
    return logits


@dataclass(frozen=True)
class AttentionEvent:
    layer_index: int
    request: AttentionRequest
    result: AttentionResult


class AttentionExecutor:
    def __init__(
        self, backend, controller: "Controller | None" = None, *, observe=None, capture=None
    ):
        self.capture = capture
        self.observe = observe
        self.backend = backend
        self.controller = controller

    def reset(self) -> None:
        if self.controller is not None:
            self.controller.reset()

    def __call__(
        self,
        request: AttentionRequest,
        *,
        layer_index: int,
        query_positions: Sequence[int] | Tensor = (),
        key_positions: Sequence[int] | Tensor = (),
        observed_queries: Sequence[int] | Tensor = (),
        controlled_queries: Sequence[int] | Tensor | None = None,
        last_state: int | Tensor | None = None,
    ) -> AttentionResult:
        """Execute one layer with the complete text-key coordinates of the current call."""
        if getattr(self.controller, "efficient", False):
            from after_tts.aci2.efficient import decode

            result = decode(
                self.controller,
                request,
                layer_index,
                key_positions,
                observed_queries,
                controlled_queries,
                last_state,
            )
            if result is not None:
                return result
        result = self.backend(request)
        controller = self.controller
        heads = () if controller is None else controller.selected_by_layer.get(layer_index, ())
        if len(heads) and len(observed_queries) and len(key_positions):
            device = request.query.device
            queries = torch.as_tensor(
                observed_queries,
                dtype=torch.long,
                device=device,
            )
            selection = AttentionSelection(
                heads,
                queries,
                torch.as_tensor(key_positions, dtype=torch.long, device=device),
            )
            positions = torch.as_tensor(query_positions, dtype=torch.long, device=device)
            visible = selection.keys[None, :] <= positions[queries, None]
            controlled_rows = (
                torch.ones_like(queries, dtype=torch.bool)
                if controlled_queries is None
                else torch.isin(
                    queries,
                    torch.as_tensor(controlled_queries, dtype=torch.long, device=device),
                )
            )
            controlled = self.backend.prepare(select_output_rows(request, selection))
            local = AttentionSelection(
                torch.arange(len(heads), device=device),
                torch.arange(selection.queries.numel(), device=device),
                selection.keys,
            )
            observe = controlled.conditional_logits
            if bool(visible.all()):
                observations = list(observe(local).unbind(dim=1))
            else:
                observations = [
                    observe(
                        AttentionSelection(
                            local.heads,
                            q.reshape(1),
                            local.keys[v],
                        )
                    )[:, 0]
                    for q, v in zip(local.queries, visible, strict=True)
                ]
            if self.capture is not None:
                endpoint, path = controller.track_rows(layer_index, observations, last_state)
                # Adapters place one prediction after any prompt rows.
                if controlled_rows[-1]:
                    self.capture.record(
                        layer_index, endpoint, path[-1], result["output"][0, heads, queries[-1]]
                    )
                return result
            controls = controller.control_rows_with_bias(
                layer_index=layer_index,
                controlled=controlled_rows.tolist(),
                last_state=last_state,
                observation_logits=observations,
            )
            applied = controlled_rows.nonzero().flatten()
            if applied.numel() and controller.config.strength:
                values = observations[0].new_zeros((len(heads), len(controls), local.keys.numel()))
                for row, (bias, v) in enumerate(zip(controls, visible, strict=True)):
                    values[:, row, v] = bias
                corrected = controlled.compute(bias=IndexedBias(local, values))
                output = result["output"].clone()
                output[0, selection.heads[:, None], selection.queries[None, applied]] = corrected[
                    "output"
                ][0, :, applied]
                result = {**result, "output": output}
                if "attention_weights" in result:
                    if "attention_weights" in corrected:
                        weights = result["attention_weights"].clone()
                        weights[0, selection.heads[:, None], selection.queries[None, applied]] = (
                            corrected["attention_weights"][0, :, applied]
                        )
                        result["attention_weights"] = weights
                    else:
                        del result["attention_weights"]
        if self.observe is not None:
            self.observe(AttentionEvent(layer_index, request, result))
        return result
