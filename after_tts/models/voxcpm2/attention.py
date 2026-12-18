from __future__ import annotations

import types
from contextlib import contextmanager

import torch


def _project_attention(module, hidden_states, position_emb):
    from voxcpm.modules.minicpm4.model import apply_rotary_pos_emb

    batch, length = hidden_states.shape[:2]
    query = (
        module.q_proj(hidden_states)
        .view(batch, length, module.num_heads, module.head_dim)
        .transpose(1, 2)
    )
    key = (
        module.k_proj(hidden_states)
        .view(batch, length, module.num_key_value_heads, module.head_dim)
        .transpose(1, 2)
    )
    value = (
        module.v_proj(hidden_states)
        .view(batch, length, module.num_key_value_heads, module.head_dim)
        .transpose(1, 2)
    )
    if position_emb is not None:
        query, key = apply_rotary_pos_emb(query, key, *position_emb)
    return query, key, value


@contextmanager
def install_attention(
    model,
    executor,
    *,
    key_positions,
    selected_queries,
    prompt_queries=range(0),
    last_state=None,
):
    """Use one tensor translation for full-sequence and cached SDK calls.

    selected_queries receives the current query/key lengths and returns the
    prediction rows in that call. Generation and fixed-feedback replay supply
    their sequence coordinates through this boundary.
    """
    from after_tts.aci2.attention import (
        AttentionRequest,
    )

    length = 0
    coordinates = {}

    def prepare(inputs, position_id=None):
        nonlocal length
        length = inputs.shape[1] if position_id is None else int(position_id) + 1
        if executor.controller is None:
            return
        query_positions = (
            torch.arange(inputs.shape[1], device=inputs.device)
            if position_id is None
            else torch.as_tensor(position_id, device=inputs.device).reshape(-1)
        )
        queries = torch.as_tensor(
            selected_queries(query_positions.numel(), length),
            device=inputs.device,
            dtype=torch.long,
        )
        positions = torch.as_tensor(key_positions, device=inputs.device, dtype=torch.long)
        positions = positions[positions < length]
        prompt_rows = (
            ((query_positions >= prompt_queries.start) & (query_positions < prompt_queries.stop))
            .nonzero()
            .flatten()
        )
        observed = torch.cat((prompt_rows, queries))
        observed = observed[(positions[None, :] <= query_positions[observed, None]).any(1)]
        coordinates.update(
            {
                "query_positions": query_positions,
                "key_positions": positions,
                "observed_queries": observed,
                "controlled_queries": queries,
                "last_state": last_state if prompt_rows.numel() else None,
            }
        )

    def compute(module, query, key, value, is_causal=False):
        result = executor(
            AttentionRequest(query, key, value, module.head_dim**-0.5, is_causal=is_causal),
            layer_index=module.layer_idx,
            **coordinates,
        )
        return result["output"].transpose(1, 2).contiguous().flatten(-2)

    original_forward, original_step = model.base_lm.forward, model.base_lm.forward_step

    def model_forward(inputs_embeds, is_causal=True):
        prepare(inputs_embeds)
        return original_forward(inputs_embeds, is_causal)

    def model_step(inputs_embeds, position_id):
        prepare(inputs_embeds, position_id)
        return original_step(inputs_embeds, position_id)

    originals = {}
    try:
        for layer in model.base_lm.layers:
            attention = layer.self_attn
            originals[attention] = (attention.forward, attention.forward_step)

            def forward(self, hidden_states, position_emb, is_causal):
                query, key, value = _project_attention(self, hidden_states, position_emb)
                output = compute(self, query, key, value, is_causal)
                return self.o_proj(output), (key, value)

            def forward_step(self, hidden_states, position_emb, position_id, kv_cache):
                query, key, value = _project_attention(self, hidden_states[:, None], position_emb)
                key_cache, value_cache = kv_cache
                key_cache[:, :, length - 1 : length] = key
                value_cache[:, :, length - 1 : length] = value
                output = compute(
                    self,
                    query,
                    key_cache[:, :, :length],
                    value_cache[:, :, :length],
                )
                return self.o_proj(output[:, 0])

            attention.forward = types.MethodType(forward, attention)
            attention.forward_step = types.MethodType(forward_step, attention)
        model.base_lm.forward, model.base_lm.forward_step = model_forward, model_step
        yield
    finally:
        model.base_lm.forward, model.base_lm.forward_step = original_forward, original_step
        for attention, (forward, step) in originals.items():
            attention.forward, attention.forward_step = forward, step


@contextmanager
def observe_generation(model, executor, *, prompt):
    """Bind the official generation boundary to the shared model attention adapter."""
    original_inference = model._inference

    def inference(self, text, text_mask, feature, feature_mask, *args, max_len, **kwargs):

        from .prompt import PromptLayout

        layout = (
            prompt.layout(text_mask, feature_mask)
            if executor.controller is not None
            else PromptLayout(range(0))
        )
        prefix_length = text_mask.shape[1]
        key_positions = range(
            layout.prompt_text.start if layout.prompt_text else layout.target_text.start,
            layout.target_text.stop,
        )
        if executor.capture is not None:
            ids = text[0, layout.target_text.start : layout.target_text.stop - 1].tolist()
            tokens = model.text_tokenizer.tokenizer.convert_ids_to_tokens(ids)
            executor.capture.begin(prompt.text, tokens + ["<audio_start>"], len(layout.prompt_text))
        executor.reset()
        last_state = len(layout.prompt_text) - 1 if layout.prompt_text else None

        def predictions(query_length, key_length):
            predicts_patch = key_length - prefix_length < int(max_len)
            return (query_length - 1,) if predicts_patch else ()

        with install_attention(
            model,
            executor,
            key_positions=key_positions,
            selected_queries=predictions,
            prompt_queries=layout.prompt_queries,
            last_state=last_state,
        ):
            for result in original_inference(
                text, text_mask, feature, feature_mask, *args, max_len=max_len, **kwargs
            ):
                if executor.capture is not None:
                    executor.capture.frames = range(len(result[1]))
                yield result

    model._inference = types.MethodType(inference, model)
    try:
        yield
    finally:
        model._inference = original_inference
