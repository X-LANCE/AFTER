"""Teacher-forced dots.tts LLM attention at continuous audio-patch decode positions."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from after_tts.aci2.attention import (
    AttentionExecutor,
    AttentionSelection,
    selected_logits,
)
from after_tts.aci2.sdpa import SDPABackend
from after_tts.models.dots_tts.attention import (
    audio_prediction_queries,
    install_attention,
    text_spans,
)
from after_tts.runtime.extraction import ExtractedAttention


@dataclass(frozen=True)
class DotsExtractor:
    model: object
    device: str
    num_layers: int
    heads_per_layer: int
    text_layout: str


def load_dots_extractor(
    model_path: str | Path,
    *,
    device: str,
    dtype: str,
    text_layout: str = "fulltext",
) -> DotsExtractor:
    from dots_tts.models.dots_tts.model import DotsTtsModel

    model = DotsTtsModel.from_pretrained(Path(model_path).resolve())
    model.core.to(device=device, dtype=getattr(torch, dtype))
    model.vocoder.to(device=device)
    model.core.llm.config._attn_implementation = "sdpa"
    model.eval()
    if text_layout != "fulltext" or model.core.mode != "flow_matching":
        raise ValueError("dots.tts Fit checkpoint disagrees with its declared text layout")
    return DotsExtractor(
        model=model,
        device=device,
        num_layers=int(model.core.llm.config.num_hidden_layers),
        heads_per_layer=int(model.core.llm.config.num_attention_heads),
        text_layout=text_layout,
    )


@torch.inference_mode()
def extract_attention(
    extractor: DotsExtractor,
    waveform: np.ndarray,
    sample_rate: int,
    text: str,
    language: str,
    *,
    selected_heads: tuple[int, ...] | None = None,
) -> ExtractedAttention:
    from dots_tts.data.pipelines.tokenizing import build_generation_schedule
    from dots_tts.data.pipelines.tts_pipeline import DEFAULT_TRAIN_TEMPLATE
    from dots_tts.utils.audio import high_quality_resample
    from dots_tts.utils.tokenizer import AUDIO_GEN_SPAN_TOKEN, require_token_id

    model = extractor.model
    waveform = np.ascontiguousarray(waveform, dtype=np.float32)
    audio = torch.from_numpy(waveform).float().reshape(1, -1)
    audio = high_quality_resample(
        audio,
        orig_sr=int(sample_rate),
        target_sr=int(model.config.vocoder.sample_rate),
    )
    samples_per_patch = int(model.config.patch_size * model.hop_size)
    audio = F.pad(audio, (0, (-audio.shape[-1]) % samples_per_patch))
    distribution = model._get_vocoder_inference().extract_latents(
        audio[None, :].to(extractor.device)
    )
    digest = hashlib.sha256(b"dots_tts_extract_v2\0")
    digest.update(waveform.tobytes())
    digest.update(text.encode())
    digest.update(language.encode())
    seed = int.from_bytes(digest.digest()[:8], "big")
    # The SDK draws noise on the latent tensor's device. Leave other generators alone.
    device = distribution.device
    with torch.random.fork_rng(devices=[device] if distribution.is_cuda else []):
        generator = (
            torch.cuda.default_generators[device.index]
            if distribution.is_cuda
            else torch.default_generator
        )
        generator.manual_seed(seed)
        sampled = model.core.io_helper.sample_from_latent(distribution)
    # Official prompt prefill drops the encoder's terminal patch before patch encoding.
    sampled = sampled[:, : -int(model.config.patch_size)]
    patch_dtype = next(model.core.patch_encoder.parameters()).dtype
    patch_embeddings = model.core.patch_encoder(sampled.to(patch_dtype))
    patch_count = int(patch_embeddings.shape[1])
    if patch_count < 2:
        raise ValueError("dots.tts attention extraction requires at least two audio patches")
    schedule = build_generation_schedule(
        text=text,
        tokenizer=model.tokenizer,
        template=DEFAULT_TRAIN_TEMPLATE,
        max_audio_tokens=patch_count,
    )
    schedule_ids = torch.tensor([schedule["schedule_ids"]], device=extractor.device)
    _, text_start, text_end = text_spans(model.tokenizer, schedule_ids, prompt_text="", text=text)
    span_id = require_token_id(model.tokenizer, AUDIO_GEN_SPAN_TOKEN)
    span_positions = torch.nonzero(schedule_ids[0] == span_id, as_tuple=False).reshape(-1)
    key_positions = torch.arange(text_start, text_end, device=extractor.device)
    query_positions = torch.tensor(
        audio_prediction_queries(span_positions.tolist()),
        device=extractor.device,
    )
    token_ids = schedule_ids[0, text_start:text_end].tolist()
    visible_lengths = torch.full((patch_count,), len(token_ids), dtype=torch.long)
    if len(span_positions) != patch_count:
        raise ValueError("dots.tts schedule/audio patch count mismatch")
    embeddings = model.core.llm.get_input_embeddings()(schedule_ids).clone()
    embeddings[:, span_positions] = patch_embeddings.to(embeddings.dtype)
    selected = (
        list(range(extractor.num_layers * extractor.heads_per_layer))
        if selected_heads is None
        else list(selected_heads)
    )
    if (
        not selected
        or len(set(selected)) != len(selected)
        or any(not 0 <= h < extractor.num_layers * extractor.heads_per_layer for h in selected)
    ):
        raise ValueError("Invalid selected dots.tts heads")
    rows, contexts = {}, {}

    def collect(event) -> None:
        request = event.request
        slots = [
            i
            for i, head in enumerate(selected)
            if head // extractor.heads_per_layer == event.layer_index
        ]
        if not slots:
            return
        heads = torch.tensor(
            [selected[i] % extractor.heads_per_layer for i in slots], device=extractor.device
        )
        keys = torch.arange(request.key.shape[2], device=extractor.device)
        parts = []
        # Reconstruct selected pre-dropout rows through the shared evidence owner;
        # SDPA still computes every output head/query. Bound diagnostic memory.
        for queries in query_positions.split(64):
            selection = AttentionSelection(heads, queries, keys)
            log_probabilities = selected_logits(request, selection).log_softmax(-1)
            parts.append(log_probabilities.index_select(-1, key_positions).exp().cpu())
        probabilities = torch.cat(parts, dim=1)
        for slot, value in zip(slots, probabilities):
            rows[slot] = value
        if selected_heads is not None:
            outputs = (
                event.result["output"][0].index_select(0, heads).index_select(1, query_positions)
            )
            for slot, value in zip(slots, outputs):
                contexts[slot] = value.detach().float().cpu()

    executor = AttentionExecutor(SDPABackend(), observe=collect)
    with install_attention(model.core, executor):
        model.core.llm(inputs_embeds=embeddings, use_cache=False, return_dict=True)
    if len(rows) != len(selected):
        raise RuntimeError("dots.tts did not capture every LLM attention layer")
    raw = torch.stack([rows[i] for i in range(len(selected))])
    text_mass = raw.sum(dim=-1)
    normalized = raw / text_mass.clamp_min(1e-20).unsqueeze(-1)
    if not torch.isfinite(normalized).all() or not torch.isfinite(text_mass).all():
        raise ValueError("non-finite dots.tts LLM attention")
    tokens = tuple(str(token) for token in model.tokenizer.convert_ids_to_tokens(token_ids))
    if selected_heads is not None:
        # The remaining template keys are part of the fitted support but own no text.
        content = model.tokenizer.encode(text, add_special_tokens=False)
        if list(content) != token_ids[: len(content)]:
            raise ValueError("dots.tts token identities differ from the recording template")
        tokens = tokens[: len(content)] + ("<tts_eos>",) * (len(tokens) - len(content))
    return ExtractedAttention(
        tokens=tokens,
        attention=normalized,
        visible_text_lengths=visible_lengths,
        contexts=None
        if selected_heads is None
        else torch.stack([contexts[i] for i in range(len(selected))], 1),
    )


def load_extractor(weights, model, *, device: str, dtype: str):
    wrapper = load_dots_extractor(
        weights.base,
        device=device,
        dtype=dtype,
        text_layout=model["input_mode"],
    )
    return partial(extract_attention, wrapper)
