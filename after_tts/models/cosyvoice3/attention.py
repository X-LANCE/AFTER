from __future__ import annotations

import types
from collections.abc import Generator, Iterable
from contextlib import contextmanager
from dataclasses import dataclass, field

import torch

from after_tts.aci2.attention import AttentionRequest
from after_tts.models.cosyvoice3.frontend import DEFAULT_INSTRUCTION

__all__ = [
    "DEFAULT_INSTRUCTION",
    "install_attention",
    "target_text_generator",
]


@dataclass
class _TextKeyTracker:
    target_token_count: int
    positions: list[int] = field(default_factory=list)
    enabled: bool = True
    prompt_token_count: int = 0
    prompt_queries: list[int] = field(default_factory=list)

    def add(self, positions: list[int]) -> None:
        self.positions.extend(int(value) for value in positions)
        if len(self.positions) > self.target_token_count + self.prompt_token_count:
            raise RuntimeError("tracked more CosyVoice3 text keys than expected")


def target_text_generator(text: str | Iterable[str]) -> Generator[str, None, None]:
    """Expose normalized target segments through CosyVoice3's text-in stream API."""

    if isinstance(text, str):
        yield text
    else:
        yield from text


def _cache_length(cache) -> int:
    return 0 if cache is None else int(cache[0][0].size(2))


def _initial_streaming_fill_index(prompt_speech_tokens: int, speech_block_size: int) -> int:
    """Place FILL at a completed prompt block, or after the first empty-prompt block."""

    if prompt_speech_tokens < 0 or speech_block_size <= 0:
        raise ValueError("invalid streaming prompt or speech block size")
    if prompt_speech_tokens == 0:
        return speech_block_size
    return (-prompt_speech_tokens) % speech_block_size


def _append_text(
    lm_input: torch.Tensor,
    text: torch.Tensor,
    *,
    cache,
    tracker: _TextKeyTracker,
) -> torch.Tensor:
    base = _cache_length(cache) + int(lm_input.shape[1])
    tracker.add(list(range(base, base + text.shape[1])))
    return torch.cat([lm_input, text], dim=1)


def _append_prompt_speech(lm_input, speech, *, cache, tracker):
    base = _cache_length(cache) + lm_input.shape[1]
    tracker.prompt_queries.extend(range(base - 1, base + speech.shape[1] - 1))
    return torch.cat([lm_input, speech], dim=1)


def _append_task(
    lm_input: torch.Tensor,
    task: torch.Tensor,
    *,
    cache,
    tracker: _TextKeyTracker,
) -> torch.Tensor:
    """Append CosyVoice3's task token as the final target-text boundary key."""

    tracker.add([_cache_length(cache) + int(lm_input.shape[1])])
    return torch.cat([lm_input, task], dim=1)


def _decode_step(llm, lm_input, cache):
    # The SDK takes only the last row. The model applies causal masking internally.
    length = lm_input.shape[1] + _cache_length(cache)
    visible = torch.ones((1, 1, length), dtype=torch.bool, device=lm_input.device)
    return llm.forward_one_step(lm_input, masks=visible, cache=cache)


@torch.inference_mode()
def _fulltext_decode(self, lm_input, sampling, min_len, max_len):
    """Run the SDK sampling loop with all cached keys visible.

    Sampling, EOS handling, stop tokens and the token-to-input embedding are unchanged.
    """
    if hasattr(self, "vllm"):
        raise ValueError("ACI2 CosyVoice3 fulltext control does not support vLLM decoding")
    out_tokens = []
    cache = None
    for i in range(max_len):
        prediction, cache = _decode_step(self.llm, lm_input, cache)
        logp = self.llm_decoder(prediction[:, -1]).log_softmax(dim=-1)
        top_ids = self.sampling_ids(
            logp.squeeze(dim=0), out_tokens, sampling, ignore_eos=i < min_len
        )
        if top_ids in self.stop_token_ids:
            break
        yield top_ids
        out_tokens.append(top_ids)
        lm_input = self.speech_embedding.weight[top_ids].reshape(1, 1, -1)


@torch.inference_mode()
def _controlled_fulltext_inference(
    self,
    text: torch.Tensor,
    text_len: torch.Tensor,
    prompt_text: torch.Tensor,
    prompt_text_len: torch.Tensor,
    prompt_speech_token: torch.Tensor,
    prompt_speech_token_len: torch.Tensor,
    embedding: torch.Tensor,
    sampling: int = 25,
    max_token_text_ratio: float = 20,
    min_token_text_ratio: float = 2,
    uuid: str = "",
    *,
    tracker: _TextKeyTracker,
):
    del embedding
    device = text.device
    target_length = int(text.shape[1])
    if target_length + 1 != tracker.target_token_count:
        raise ValueError(
            "CosyVoice3 target token count changed before fulltext inference; "
            "the final <task> key must be included"
        )
    combined = torch.cat([prompt_text, text], dim=1)
    combined_len = text_len + prompt_text_len
    text_emb = self.llm.model.model.embed_tokens(combined)
    if 151646 not in combined:
        raise ValueError("CosyVoice3 prompt is missing <|endofprompt|>")
    sos = self.speech_embedding.weight[self.sos].reshape(1, 1, -1)
    task = self.speech_embedding.weight[self.task_id].reshape(1, 1, -1)
    if int(prompt_speech_token_len.item()) != 0:
        prompt_speech = self.speech_embedding(prompt_speech_token)
    else:
        prompt_speech = torch.zeros(1, 0, self.llm_input_size, dtype=text_emb.dtype, device=device)
    lm_input = torch.cat([sos, text_emb], dim=1)
    text_start = 2 + prompt_text.flatten().tolist().index(151646)
    target_start = 1 + int(prompt_text.shape[1])
    tracker.prompt_token_count = target_start - text_start
    tracker.add(list(range(text_start, target_start + target_length)))
    lm_input = _append_task(lm_input, task, cache=None, tracker=tracker)
    lm_input = _append_prompt_speech(lm_input, prompt_speech, cache=None, tracker=tracker)
    min_len = int((combined_len - prompt_text_len) * min_token_text_ratio)
    max_len = int((combined_len - prompt_text_len) * max_token_text_ratio)
    yield from _fulltext_decode(self, lm_input, sampling, min_len, max_len)


@torch.inference_mode()
def _controlled_streaming_inference(
    self,
    text: Generator,
    prompt_text: torch.Tensor,
    prompt_text_len: torch.Tensor,
    prompt_speech_token: torch.Tensor,
    prompt_speech_token_len: torch.Tensor,
    embedding: torch.Tensor,
    sampling: int = 25,
    max_token_text_ratio: float = 20,
    min_token_text_ratio: float = 2,
    *,
    tracker: _TextKeyTracker,
):
    del prompt_text_len, embedding, max_token_text_ratio, min_token_text_ratio
    device = prompt_text.device
    sos = self.speech_embedding.weight[self.sos].reshape(1, 1, -1)
    task = self.speech_embedding.weight[self.task_id].reshape(1, 1, -1)
    if int(prompt_speech_token_len.item()) != 0:
        prompt_speech = self.speech_embedding(prompt_speech_token)
    else:
        prompt_speech = torch.zeros(
            1, 0, self.llm_input_size, dtype=prompt_text.dtype, device=device
        )
    if 151646 not in prompt_text:
        raise ValueError("CosyVoice3 prompt is missing <|endofprompt|>")
    eop_index = prompt_text.flatten().tolist().index(151646)
    prefix = self.llm.model.model.embed_tokens(prompt_text[:, : eop_index + 1])
    lm_input = torch.cat([sos, prefix], dim=1)
    text_cache = self.llm.model.model.embed_tokens(prompt_text[:, eop_index + 1 :])
    tracker.prompt_token_count = text_cache.shape[1]
    out_tokens: list[int] = []
    cache = None
    next_fill_index = _initial_streaming_fill_index(
        int(prompt_speech_token.shape[1]), self.mix_ratio[1]
    )

    for this_text in text:
        embedded = self.llm.model.model.embed_tokens(this_text)
        text_cache = torch.cat([text_cache, embedded], dim=1)
        while prompt_speech.size(1) != 0:
            if text_cache.size(1) < self.mix_ratio[0]:
                break
            block_text = text_cache[:, : self.mix_ratio[0]]
            block_speech = prompt_speech[:, : self.mix_ratio[1]]
            lm_input = _append_text(
                lm_input,
                block_text,
                cache=cache,
                tracker=tracker,
            )
            lm_input = _append_prompt_speech(lm_input, block_speech, cache=cache, tracker=tracker)
            text_cache = text_cache[:, self.mix_ratio[0] :]
            prompt_speech = prompt_speech[:, self.mix_ratio[1] :]

        if prompt_speech.size(1) == 0:
            if (out_tokens and out_tokens[-1] == self.fill_token) or (
                not out_tokens and lm_input.size(1) == 1
            ):
                if text_cache.size(1) < self.mix_ratio[0]:
                    continue
                block_text = text_cache[:, : self.mix_ratio[0]]
                lm_input = _append_text(
                    lm_input,
                    block_text,
                    cache=cache,
                    tracker=tracker,
                )
                text_cache = text_cache[:, self.mix_ratio[0] :]
            while True:
                forced_fill = next_fill_index != -1 and len(out_tokens) == next_fill_index
                tracker.enabled = not forced_fill
                prediction, cache = _decode_step(self.llm, lm_input, cache)
                logp = self.llm_decoder(prediction[:, -1]).log_softmax(dim=-1)
                if forced_fill:
                    top_id = self.fill_token
                    next_fill_index += self.mix_ratio[1] + 1
                else:
                    # The inherited sampler masks speech_token_size, but
                    # CosyVoice3 places EOS at speech_token_size + 1.
                    logp[..., self.eos_token] = -float("inf")
                    top_id = self.sampling_ids(
                        logp.squeeze(0), out_tokens, sampling, ignore_eos=True
                    )
                top_id = int(top_id)
                if top_id == self.fill_token:
                    next_fill_index = len(out_tokens) + self.mix_ratio[1] + 1
                out_tokens.append(top_id)
                if top_id >= self.speech_token_size:
                    if top_id == self.fill_token:
                        lm_input = lm_input[:, :0]
                        break
                    raise ValueError(f"unexpected CosyVoice3 streaming control token: {top_id}")
                yield top_id
                lm_input = self.speech_embedding.weight[top_id].reshape(1, 1, -1)

    if text_cache.shape[1]:
        lm_input = _append_text(
            lm_input,
            text_cache,
            cache=cache,
            tracker=tracker,
        )
    lm_input = _append_task(lm_input, task, cache=cache, tracker=tracker)
    lm_input = _append_prompt_speech(lm_input, prompt_speech, cache=cache, tracker=tracker)
    if len(tracker.positions) != tracker.target_token_count + tracker.prompt_token_count:
        raise RuntimeError(
            f"tracked {len(tracker.positions)} text keys, expected "
            f"{tracker.prompt_token_count + tracker.target_token_count}"
        )
    while True:
        tracker.enabled = True
        prediction, cache = _decode_step(self.llm, lm_input, cache)
        logp = self.llm_decoder(prediction[:, -1]).log_softmax(dim=-1)
        top_id = int(self.sampling_ids(logp.squeeze(0), out_tokens, sampling, ignore_eos=False))
        out_tokens.append(top_id)
        if top_id >= self.speech_token_size:
            # Once all text has been supplied, FILL also ends decoding.
            if top_id in (self.eos_token, self.fill_token):
                break
            raise ValueError(f"unexpected CosyVoice3 final control token: {top_id}")
        yield top_id
        lm_input = self.speech_embedding.weight[top_id].reshape(1, 1, -1)


@contextmanager
def install_attention(llm, executor, *, text_layout, target_token_count, silent_tokens=()):
    """Connect SDK attention tensors and generated text coordinates to the executor."""
    if text_layout not in {"fulltext", "streaming"} or target_token_count <= 0:
        raise ValueError("explicit text layout and positive target token count required")
    from transformers.models.qwen2 import modeling_qwen2

    executor.reset()
    tracker = _TextKeyTracker(target_token_count=target_token_count)
    selected_modules = {id(layer.self_attn) for layer in llm.llm.model.model.layers}
    original_attention = modeling_qwen2.eager_attention_forward
    if text_layout == "fulltext":
        method, decode = "inference", _controlled_fulltext_inference
    else:
        method, decode = "inference_bistream", _controlled_streaming_inference
    original_inference = getattr(llm, method)
    original_implementation = llm.llm.model.config._attn_implementation

    coordinates = {}

    def prepare(module, args, kwargs):
        if executor.controller is None:
            return
        inputs = kwargs.get("inputs_embeds")
        if inputs is None:
            inputs = kwargs["input_ids"]
        past_key_values = kwargs.get("past_key_values")
        offset = 0 if past_key_values is None else past_key_values.get_seq_length()
        absolute_queries = torch.arange(inputs.shape[1], device=inputs.device) + offset
        key_length = offset + inputs.shape[1]
        positions = [p for p in tracker.positions if p < key_length]
        predictions = [absolute_queries.numel() - 1] if tracker.enabled and positions else []
        prompt_rows = [p - offset for p in tracker.prompt_queries if offset <= p < key_length]
        queries = prompt_rows + predictions
        controlled = predictions
        last_state = (
            tracker.prompt_token_count - 1 if prompt_rows and tracker.prompt_token_count else None
        )
        coordinates.update(
            {
                "query_positions": absolute_queries,
                "key_positions": positions,
                "observed_queries": queries,
                "controlled_queries": controlled,
                "last_state": last_state,
            }
        )

    def attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        if id(module) not in selected_modules:
            return original_attention(
                module, query, key, value, attention_mask, scaling, dropout, **kwargs
            )
        request = AttentionRequest(
            query, key, value, scaling, attention_mask, dropout=dropout if module.training else 0.0
        )
        result = executor(request, layer_index=int(module.layer_idx), **coordinates)
        return result["output"].transpose(1, 2).contiguous(), result.get("attention_weights")

    # The SDK joins its LLM worker without propagating exceptions. A partial
    # token sequence can otherwise be decoded into a plausible truncated WAV.
    complete = False

    def inference(self, *args, **kwargs):
        nonlocal complete
        complete = False
        silent = 0
        for token in decode(self, *args, **kwargs, tracker=tracker):
            if executor.capture is not None:
                executor.capture.prompt_keys = tracker.prompt_token_count
                # The SDK drops consecutive silence tokens after the fifth.
                silent = silent + 1 if token in silent_tokens else 0
                if silent <= 5:
                    executor.capture.commit()
            yield token
        complete = True

    hook = llm.llm.model.model.register_forward_pre_hook(prepare, with_kwargs=True)
    llm.llm.model.config._attn_implementation = "eager"
    modeling_qwen2.eager_attention_forward = attention
    setattr(llm, method, types.MethodType(inference, llm))
    try:
        yield
        if not complete:
            raise RuntimeError("CosyVoice3 decoding did not complete")
    finally:
        hook.remove()
        setattr(llm, method, original_inference)
        modeling_qwen2.eager_attention_forward = original_attention
        llm.llm.model.config._attn_implementation = original_implementation
