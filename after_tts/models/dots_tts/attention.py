"""Qwen2 tensors and official dots.tts audio-prediction coordinates."""

from __future__ import annotations

from contextlib import contextmanager
from itertools import pairwise
from types import MethodType

import torch

from after_tts.aci2.attention import AttentionRequest


def text_spans(tokenizer, schedule, *, prompt_text: str, text: str, capture=None):
    """Locate prompt/target text starts and the audio boundary in the fulltext schedule."""
    from dots_tts.utils.tokenizer import AUDIO_GEN_SPAN_TOKEN, require_token_id

    if schedule.ndim != 2 or schedule.shape[0] != 1 or not text:
        raise ValueError("dots.tts requires a batch-1 schedule and nonempty target text")
    encoded = tokenizer(prompt_text + text, add_special_tokens=False, return_offsets_mapping=True)
    text_ids = [int(value) for value in encoded["input_ids"]]
    offsets = encoded["offset_mapping"]
    if not text_ids or len(offsets) != len(text_ids):
        raise ValueError("dots.tts tokenizer did not provide target text offsets")
    target_offset = next((i for i, (_, end) in enumerate(offsets) if end > len(prompt_text)), None)
    if target_offset is None:
        raise ValueError("target text has no LLM tokens")
    ids = [int(value) for value in schedule[0].tolist()]
    matches = [
        i for i in range(len(ids) - len(text_ids) + 1) if ids[i : i + len(text_ids)] == text_ids
    ]
    if len(matches) != 1:
        raise ValueError("cannot uniquely locate combined text in dots.tts schedule")
    first_audio = ids.index(require_token_id(tokenizer, AUDIO_GEN_SPAN_TOKEN))
    start = matches[0] + target_offset
    if start >= first_audio:
        raise ValueError("target text must precede audio spans")
    if capture is not None:
        tokens = tokenizer.convert_ids_to_tokens(text_ids[target_offset:])
        # A byte-pair token at the join can contain the end of the prompt.
        overlap = prompt_text[offsets[target_offset][0] :]
        tokens[0] = tokens[0][len(overlap.encode()) :]
        tokens += ["<tts_eos>"] * (first_audio - start - len(tokens))
        capture.begin(text, tokens, target_offset)
    return matches[0], start, first_audio


def audio_prediction_queries(audio_positions):
    """Each patch uses the immediately preceding text or audio query."""
    positions = [int(position) for position in audio_positions]
    if not positions or positions[0] <= 0 or any(b <= a for a, b in pairwise(positions)):
        raise ValueError("audio positions must be positive and strictly increasing")
    return [position - 1 for position in positions]


@contextmanager
def install_attention(
    core,
    executor,
    *,
    key_positions=(),
    selected_queries=(),
    controlled_queries=None,
    last_state=None,
):
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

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
        absolute_queries = (
            torch.arange(inputs.shape[1], device=inputs.device) + offset
            if cache_position is None
            else cache_position.to(inputs.device).reshape(-1)
        )
        positions = key_positions() if callable(key_positions) else key_positions
        rows = selected_queries() if callable(selected_queries) else selected_queries
        # Online calls select the final query; replay supplies explicit rows.
        if rows is None:
            rows = [absolute_queries.numel() - 1]
        positions = torch.as_tensor(positions, device=absolute_queries.device, dtype=torch.long)
        positions = positions[positions <= absolute_queries[-1]]
        rows = torch.as_tensor(rows, device=absolute_queries.device, dtype=torch.long)
        rows = rows[(positions[None, :] <= absolute_queries[rows, None]).any(1)]
        coordinates.update(
            {
                "query_positions": absolute_queries,
                "key_positions": positions,
                "observed_queries": rows,
                "controlled_queries": controlled_queries()
                if callable(controlled_queries)
                else controlled_queries,
                "last_state": last_state() if callable(last_state) else last_state,
            }
        )

    originals = {}
    hook = core.llm.model.register_forward_pre_hook(prepare, with_kwargs=True)
    try:
        for layer in core.llm.model.layers:
            module = layer.self_attn
            originals[module] = module.forward

            def forward(
                self,
                hidden_states,
                position_embeddings,
                attention_mask=None,
                past_key_values=None,
                cache_position=None,
                **kwargs,
            ):
                if hidden_states.shape[0] != 1:
                    raise ValueError("dots.tts attention requires batch size one")
                if "past_key_value" in kwargs:
                    raise ValueError("dots.tts requires the pinned Qwen2 cache interface")
                shape = hidden_states.shape[:-1]
                projected = (*shape, -1, self.head_dim)
                query = self.q_proj(hidden_states).view(projected).transpose(1, 2)
                key = self.k_proj(hidden_states).view(projected).transpose(1, 2)
                value = self.v_proj(hidden_states).view(projected).transpose(1, 2)
                cos, sin = position_embeddings
                query, key = apply_rotary_pos_emb(query, key, cos, sin)
                if past_key_values is not None:
                    key, value = past_key_values.update(
                        key,
                        value,
                        self.layer_idx,
                        {"sin": sin, "cos": cos, "cache_position": cache_position},
                    )
                request = AttentionRequest(
                    query.to(value.dtype),
                    key.to(value.dtype),
                    value,
                    self.scaling,
                    attention_mask,
                    is_causal=attention_mask is None and query.shape[2] > 1,
                    dropout=self.attention_dropout if self.training else 0.0,
                )
                result = executor(request, layer_index=int(self.layer_idx), **coordinates)
                output = result["output"].transpose(1, 2).contiguous().reshape(*shape, -1)
                return self.o_proj(output), result.get("attention_weights")

            module.forward = MethodType(forward, module)
        yield
    finally:
        hook.remove()
        for module, original in originals.items():
            module.forward = original


@contextmanager
def install_online_attention(model, executor, *, prompt_start, text_start, text_end):
    """Follow fulltext prediction boundaries in the unchanged official loop."""
    executor.reset()
    positions = list(range(prompt_start, text_end))
    controlled = None
    terminal = None
    selection = ()
    schedule = None
    position = 0
    placeholders = set()
    drop_prompt = False
    stopped = False
    originals = {
        name: getattr(model, name)
        for name in (
            "_prefill",
            "_consume_audio_patch",
            "_consume_text_schedule",
            "_should_stop_after_current_audio",
        )
    }

    def prefill(generation_schedule, **kwargs):
        nonlocal selection, schedule, position, placeholders, controlled, terminal, drop_prompt
        schedule = generation_schedule
        placeholders = kwargs["audio_placeholder_ids"]
        prompt = kwargs["prompt_patches"]
        count = 0 if prompt is None else prompt.shape[1]
        drop_prompt = count > 0
        if count:
            selection = audio_prediction_queries(kwargs["span_positions"][: count + 1].tolist())
            controlled = ()
            terminal = text_start - prompt_start - 1 if text_start > prompt_start else None
        else:
            selection = None
        try:
            position = originals["_prefill"](generation_schedule, **kwargs)
            return position
        finally:
            selection = ()
            controlled = None
            terminal = None

    def stop(*args, **kwargs):
        nonlocal stopped
        stopped = bool(originals["_should_stop_after_current_audio"](*args, **kwargs))
        return stopped

    def consume_audio(*args, **kwargs):
        nonlocal selection, position, drop_prompt
        # The SDK discards the first regenerated prompt patch.
        if drop_prompt:
            drop_prompt = False
        elif executor.capture is not None:
            executor.capture.commit()
        following = model._next_token_is_audio_span(
            schedule, position=position, audio_placeholder_ids=placeholders
        )
        selection = None if following and not stopped else ()
        try:
            return originals["_consume_audio_patch"](*args, **kwargs)
        finally:
            selection = ()
            position += 1

    def consume_text(generation_schedule, **kwargs):
        nonlocal selection, position
        next_audio = kwargs["next_audio_position"]
        selection = None if next_audio < generation_schedule.shape[1] else ()
        try:
            position = originals["_consume_text_schedule"](generation_schedule, **kwargs)
            return position
        finally:
            selection = ()

    model._prefill = prefill
    model._consume_audio_patch = consume_audio
    model._consume_text_schedule = consume_text
    model._should_stop_after_current_audio = stop
    try:
        with install_attention(
            model.core,
            executor,
            key_positions=positions,
            selected_queries=lambda: selection,
            controlled_queries=lambda: controlled,
            last_state=lambda: terminal,
        ):
            yield
    finally:
        for name, original in originals.items():
            setattr(model, name, original)
