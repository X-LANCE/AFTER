from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import torch

from after_tts.aci2.attention import AttentionExecutor
from after_tts.aci2.eager import EagerBackend
from after_tts.runtime.extraction import (
    ExtractedAttention,
    TextAttentionCapture,
    resample,
)

from .attention import install_attention


@dataclass(frozen=True)
class VoxCPM2Extractor:
    model: object
    model_path: Path
    num_layers: int
    heads_per_layer: int


def load_voxcpm2_extractor(
    model_path: str | Path,
    *,
    device: str,
    dtype: str,
) -> VoxCPM2Extractor:
    from voxcpm.model.voxcpm2 import VoxCPM2Model

    model_path = Path(model_path).resolve()
    model = VoxCPM2Model.from_local(
        str(model_path),
        optimize=False,
        device=device,
    )
    expected_dtype = getattr(torch, dtype)
    actual_dtype = next(model.base_lm.parameters()).dtype
    if actual_dtype != expected_dtype:
        raise ValueError(
            f"VoxCPM2 base_lm loaded as {actual_dtype}, but extraction dtype is {expected_dtype}"
        )

    # Paired-forward extraction only needs these modules. Removing the residual
    # LM and diffusion decoder releases their weights without changing base_lm.
    for name in (
        "residual_lm",
        "feat_decoder",
        "lm_to_dit_proj",
        "res_to_dit_proj",
        "fusion_concat_proj",
        "stop_proj",
        "stop_actn",
        "stop_head",
    ):
        if hasattr(model, name):
            setattr(model, name, None)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return VoxCPM2Extractor(
        model=model,
        model_path=model_path,
        num_layers=int(model.config.lm_config.num_hidden_layers),
        heads_per_layer=int(model.config.lm_config.num_attention_heads),
    )


@torch.inference_mode()
def _encode_audio_patches(model, waveform: np.ndarray, sample_rate: int) -> torch.Tensor:
    target_rate = int(model.audio_vae.sample_rate)
    waveform = resample(waveform, sample_rate, target_rate)
    audio = torch.from_numpy(waveform).unsqueeze(0)
    patch_samples = int(model.audio_vae.hop_length) * int(model.patch_size)
    remainder = int(audio.shape[-1]) % patch_samples
    if remainder:
        audio = torch.nn.functional.pad(audio, (0, patch_samples - remainder))
    latent = model.audio_vae.encode(audio.to(model.device), target_rate)
    if latent.ndim != 3 or latent.shape[0] != 1:
        raise ValueError(f"unexpected AudioVAE latent shape: {tuple(latent.shape)}")
    if latent.shape[-1] % model.patch_size:
        raise ValueError("AudioVAE latent length is not divisible by patch_size")
    return (
        latent.transpose(1, 2)
        .reshape(1, -1, model.patch_size, model.audio_vae.latent_dim)
        .to(model.device)
    )


def _build_paired_inputs(
    model,
    text_ids: list[int],
    audio_patches: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reproduce the official no-reference TTS packer for one sample."""

    device = torch.device(model.device)
    text_len = len(text_ids)
    speech_steps = int(audio_patches.shape[1])
    text_tokens = torch.tensor(
        [text_ids + [0] * speech_steps + [int(model.audio_end_token)]],
        dtype=torch.long,
        device=device,
    )
    zero_audio = torch.zeros(
        1,
        text_len + 1,
        model.patch_size,
        model.audio_vae.latent_dim,
        dtype=audio_patches.dtype,
        device=device,
    )
    audio_features = torch.cat(
        (zero_audio[:, :text_len], audio_patches, zero_audio[:, -1:]),
        dim=1,
    )
    text_mask = torch.cat(
        (
            torch.ones(text_len, device=device),
            torch.zeros(speech_steps, device=device),
            torch.ones(1, device=device),
        )
    )[None]
    audio_mask = torch.cat(
        (
            torch.zeros(text_len, device=device),
            torch.ones(speech_steps, device=device),
            torch.zeros(1, device=device),
        )
    )[None]
    return text_tokens, audio_features, text_mask, audio_mask


@torch.inference_mode()
def extract_attention(
    extractor: VoxCPM2Extractor,
    waveform: np.ndarray,
    sample_rate: int,
    text: str,
    language: str,
    *,
    selected_heads=None,
) -> ExtractedAttention:
    model = extractor.model
    audio_patches = _encode_audio_patches(model, waveform, sample_rate)
    speech_steps = int(audio_patches.shape[1])

    text_ids = [int(value) for value in model.text_tokenizer(text)]
    raw_tokens = model.text_tokenizer.tokenizer.convert_ids_to_tokens(text_ids)
    text_ids.append(int(model.audio_start_token))
    text_len = len(text_ids)
    tokens = tuple([str(token) for token in raw_tokens] + ["<audio_start>"])
    # Match AudioFeatureProcessingPacker.process_tts_data exactly through the
    # target span.  The trailing audio_end/zero feature is a future token for
    # causal base_lm attention, but it must still be present because feat_encoder
    # is bidirectional and embeds all audio-feature positions jointly.
    text_tokens, audio_features, text_mask, audio_mask = _build_paired_inputs(
        model,
        text_ids,
        audio_patches,
    )

    model_dtype = next(model.base_lm.parameters()).dtype
    feature_embedding = model.enc_to_lm_proj(model.feat_encoder(audio_features.to(model_dtype)))
    scale = float(getattr(model.config.lm_config, "scale_emb", 1.0))
    if not bool(getattr(model.config.lm_config, "use_mup", False)):
        scale = 1.0
    text_embedding = model.base_lm.embed_tokens(text_tokens) * scale
    combined = (
        text_mask[..., None] * text_embedding + audio_mask[..., None] * feature_embedding
    ).to(model_dtype)

    queries = range(text_len - 1, text_len - 1 + speech_steps)
    capture = TextAttentionCapture(
        queries=queries,
        text_keys=range(text_len),
        tokens=tokens,
    )
    with (
        capture.selected_values(model.base_lm.layers, extractor.heads_per_layer, selected_heads),
        install_attention(
            model,
            AttentionExecutor(EagerBackend(), observe=capture.observe),
            key_positions=range(text_len),
            selected_queries=lambda *_: queries,
        ),
    ):
        model.base_lm(inputs_embeds=combined, is_causal=True)
    return capture.result(num_layers=extractor.num_layers, selected_heads=selected_heads)


def load_extractor(weights, model, *, device, dtype):
    if model["input_mode"] != "fulltext":
        raise ValueError("VoxCPM2 extraction requires complete weights and fulltext layout")
    extractor = load_voxcpm2_extractor(weights.base, device=device, dtype=dtype)
    return partial(extract_attention, extractor)
