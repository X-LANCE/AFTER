from __future__ import annotations

import types
from contextlib import contextmanager

import torch

__all__ = ["install_attention"]


@contextmanager
def install_attention(
    talker,
    executor,
    *,
    text_start,
    text_end,
    prompt_queries=range(0),
    last_state=None,
):
    """Translate Talker tensors and token coordinates to the shared executor."""
    from qwen_tts.core.models.modeling_qwen3_tts import apply_multimodal_rotary_pos_emb

    from after_tts.aci2.attention import (
        AttentionRequest,
    )

    coordinates = {}

    def prepare(module, args, kwargs):
        if executor.controller is None:
            return
        inputs = kwargs.get("inputs_embeds")
        if inputs is None:
            inputs = kwargs["input_ids"]
        past_key_values = kwargs.get("past_key_values")
        cache_position = kwargs.get("cache_position")
        offset = 0 if past_key_values is None else past_key_values.get_seq_length()
        query_positions = (
            torch.arange(inputs.shape[1], device=inputs.device) + offset
            if cache_position is None
            else cache_position.to(inputs.device).reshape(-1)
        )
        positions = torch.arange(text_start, max(text_start, text_end), device=inputs.device)
        positions = positions[positions <= query_positions[-1]]
        prediction_rows = torch.arange(query_positions.numel(), device=query_positions.device)
        prediction_rows = prediction_rows[
            (query_positions[0] > 0) | (prediction_rows == query_positions.numel() - 1)
        ]
        prompt_rows = (
            ((query_positions >= prompt_queries.start) & (query_positions < prompt_queries.stop))
            .nonzero()
            .flatten()
        )
        observed = torch.cat((prompt_rows, prediction_rows))
        observed = observed[(positions[None, :] <= query_positions[observed, None]).any(1)]
        coordinates.update(
            {
                "query_positions": query_positions,
                "key_positions": positions,
                "observed_queries": observed,
                "controlled_queries": prediction_rows,
                "last_state": last_state if prompt_rows.numel() else None,
            }
        )

    originals = {}
    hook = talker.model.register_forward_pre_hook(prepare, with_kwargs=True)
    original_implementation = talker.model.config._attn_implementation
    # Target the Talker config while preserving the predictor's independent backend.
    talker.model.config._attn_implementation = {"": "sdpa"}
    try:
        for layer in talker.model.layers:
            attention = layer.self_attn
            originals[attention] = attention.forward

            def forward(
                self,
                hidden_states,
                position_embeddings,
                attention_mask,
                past_key_values=None,
                cache_position=None,
                **kwargs,
            ):
                input_shape = hidden_states.shape[:-1]
                hidden_shape = (*input_shape, -1, self.head_dim)
                query = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
                key = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
                value = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                cos, sin = position_embeddings
                query, key = apply_multimodal_rotary_pos_emb(
                    query,
                    key,
                    cos,
                    sin,
                    self.rope_scaling["mrope_section"],
                    self.rope_scaling["interleaved"],
                )
                # Normalize before caching: SDK caches may initialize V from K's dtype.
                # RoPE and FP32 normalization weights can promote projected Q/K.
                query, key = query.to(value.dtype), key.to(value.dtype)
                if past_key_values is not None:
                    key, value = past_key_values.update(
                        key,
                        value,
                        self.layer_idx,
                        {"sin": sin, "cos": cos, "cache_position": cache_position},
                    )
                request = AttentionRequest(
                    query=query,
                    key=key,
                    value=value,
                    scale=self.scaling,
                    mask=attention_mask,
                    is_causal=attention_mask is None and query.shape[2] > 1,
                    dropout=self.attention_dropout if self.training else 0.0,
                )
                result = executor(request, layer_index=self.layer_idx, **coordinates)
                output = result["output"].transpose(1, 2).contiguous().reshape(*input_shape, -1)
                return self.o_proj(output), result.get("attention_weights")

            attention.forward = types.MethodType(forward, attention)
        yield
    finally:
        hook.remove()
        talker.model.config._attn_implementation = {"": original_implementation}
        for attention, original in originals.items():
            attention.forward = original
