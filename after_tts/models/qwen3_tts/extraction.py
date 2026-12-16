from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import torch

from after_tts.runtime.extraction import ExtractedAttention, TextAttentionCapture

from .generation import text_codec_prefix


@dataclass(frozen=True)
class PairedForwardInputs:
    inputs_embeds: torch.Tensor
    attention_mask: torch.Tensor
    text_start: int
    text_end: int
    query_start: int
    prediction_steps: int
    tokens: tuple[str, ...]


def load_qwen_wrapper(
    model_path: str | Path,
    *,
    device: str,
    dtype: str,
):
    from after_tts.models.qwen3_tts.weights import load_model

    wrapper = load_model(model_path, device=device, dtype=getattr(torch, dtype))
    if wrapper.model.tts_model_type != "base":
        raise ValueError("offline paired-data extraction requires a Qwen3-TTS Base model")
    return wrapper


@torch.inference_mode()
def build_paired_forward_inputs(
    wrapper,
    waveform: np.ndarray,
    sample_rate: int,
    text: str,
    language: str,
    *,
    text_layout: str,
) -> PairedForwardInputs:
    """Build one paired text-speech teacher-forced sequence, including text EOS."""

    if text_layout not in {"fulltext", "streaming"}:
        raise ValueError("text_layout must be fulltext or streaming")

    model = wrapper.model
    talker = model.talker
    sample_item = wrapper.create_voice_clone_prompt(
        ref_audio=(waveform, sample_rate),
        ref_text=text,
        x_vector_only_mode=False,
    )[0]
    if sample_item.ref_code is None:
        raise RuntimeError("Qwen speech tokenizer did not return reference codec tokens")
    sample_item.ref_code = sample_item.ref_code.to(talker.device)
    sample_item.ref_spk_embedding = sample_item.ref_spk_embedding.to(talker.device)
    encoded_speech = wrapper._prompt_items_to_voice_clone_prompt([sample_item])
    speaker_embed = model.generate_speaker_prompt(encoded_speech)[0]

    input_id = wrapper._tokenize_texts([wrapper._build_assistant_text(text)])[0]
    content_ids = input_id[:, 3:-5]
    raw_tokens = wrapper.processor.tokenizer.convert_ids_to_tokens(
        [int(value) for value in content_ids[0].detach().cpu().tolist()]
    )
    tokens = tuple([str(token) for token in raw_tokens] + ["<tts_eos>"])
    language_id = (
        None
        if language.lower() == "auto"
        else model.config.talker_config.codec_language_id[
            {"en": "english", "zh": "chinese"}.get(language.lower(), language.lower())
        ]
    )
    prefix, tts_eos_embed, tts_pad_embed = text_codec_prefix(
        model, talker, input_id, language_id, speaker_embed
    )

    empty_reference_text = torch.empty((1, 0), device=talker.device, dtype=input_id.dtype)
    icl_input_embed, _ = model.generate_icl_prompt(
        text_id=content_ids,
        ref_id=empty_reference_text,
        ref_code=sample_item.ref_code,
        tts_pad_embed=tts_pad_embed,
        tts_eos_embed=tts_eos_embed,
        non_streaming_mode=text_layout == "fulltext",
    )
    text_start = int(prefix.shape[1])
    text_end = text_start + len(tokens)
    prediction_steps = int(sample_item.ref_code.shape[0]) + 1
    inputs_embeds = torch.cat([prefix, icl_input_embed], dim=1)
    query_start = text_end if text_layout == "fulltext" else text_start
    return PairedForwardInputs(
        inputs_embeds=inputs_embeds,
        attention_mask=torch.ones(inputs_embeds.shape[:2], dtype=torch.long, device=talker.device),
        text_start=text_start,
        text_end=text_end,
        query_start=query_start,
        prediction_steps=prediction_steps,
        tokens=tokens,
    )


@torch.inference_mode()
def extract_attention(
    wrapper,
    waveform: np.ndarray,
    sample_rate: int,
    text: str,
    language: str,
    *,
    text_layout: str = "fulltext",
    selected_heads=None,
) -> ExtractedAttention:
    paired = build_paired_forward_inputs(
        wrapper,
        waveform,
        sample_rate,
        text,
        language,
        text_layout=text_layout,
    )
    model = wrapper.model.talker
    capture = TextAttentionCapture(
        queries=range(paired.query_start, paired.query_start + paired.prediction_steps),
        text_keys=range(paired.text_start, paired.text_end),
        tokens=paired.tokens,
    )
    return capture.discrete(model, model.model.layers, paired, selected_heads)


def load_extractor(weights, model, *, device, dtype):
    wrapper = load_qwen_wrapper(weights.base, device=device, dtype=dtype)
    return partial(extract_attention, wrapper, text_layout=model["input_mode"])
