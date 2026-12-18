"""Fused reverse-KL control and split attention for full-text, batch-one decode."""

import torch


def decode(owner, request, layer, keys, rows, controlled, last):
    if request.query.shape[2] != 1 or layer not in owner.selected_by_layer or not len(rows):
        return None
    if last is not None or (controlled is not None and not len(controlled)):
        return None
    if layer not in owner._batched_scores:
        return None  # native prefill establishes the frontier
    from .kernels.long_attention import LongDecode

    length = request.key.shape[2]
    if length > 65536 or not request.query.is_cuda:
        raise ValueError("Fused attention requires CUDA and a cache of at most 65536 tokens")
    kernel = getattr(owner, "decode_kernel", None)
    if kernel is None:
        positions = tuple(int(v) for v in keys)
        kernel = LongDecode(
            owner,
            positions,
            torch.tensor([length], device=request.key.device),
            length,
        )
        kernel.import_frontier()
        owner.decode_kernel = kernel
    if len(keys) != kernel.t or not torch.equal(
        torch.as_tensor(keys, device=kernel.keys.device), kernel.keys
    ):
        raise ValueError("Fused decode requires constant text support")
    if length != kernel.capacity:
        if length < kernel.capacity:
            raise ValueError("Non-append-only decode cache")
        kernel.capacity = length
        kernel.length.fill_(length)
        if length > kernel.key_map.numel():
            capacity = min(65536, max(length, kernel.key_map.numel() * 2))
            kernel.key_map = torch.nn.functional.pad(
                kernel.key_map, (0, capacity - kernel.key_map.numel()), value=-1
            )
    with torch.cuda.device(request.query.device):
        result = kernel(request, layer_index=layer)
    owner._batched_scores[layer] = kernel.layers[layer].frontier
    owner._batched_states[layer] = kernel.layers[layer].state
    return result
