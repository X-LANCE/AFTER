from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import torch

from after_tts.runtime.extraction import (
    ExtractedAttention,
    TextAttentionCapture,
    resample,
)

from .frontend import DEFAULT_INSTRUCTION

COSYVOICE3_TASK_BOUNDARY_TOKEN = "<task>"


@dataclass(frozen=True)
class CosyVoice3PairedInputs:
    inputs_embeds: torch.Tensor
    attention_mask: torch.Tensor
    text_keys: list[int]
    queries: list[int]
    tokens: tuple[str, ...]


@dataclass(frozen=True)
class CosyVoice3Extractor:
    llm: object
    tokenizer: object
    speech_tokenizer_session: object
    text_chunk: int
    speech_chunk: int


def _pack(prefix, text, task, speech, *, text_layout, text_chunk, speech_chunk):
    """Build embeddings and their text and speech coordinates in the same pass."""
    if text_layout not in {"fulltext", "streaming"} or min(text_chunk, speech_chunk) <= 0:
        raise ValueError("Invalid text layout or block sizes")
    blocks = len(text) // text_chunk if text_layout == "streaming" else 0
    if len(speech) <= blocks * speech_chunk:
        raise ValueError("CosyVoice3 needs speech after the final text block")
    pieces = [prefix]
    keys, queries = [], []
    cursor = len(prefix)
    for _ in range(blocks):
        pieces.extend((text[:text_chunk], speech[:speech_chunk]))
        keys.extend(range(cursor, cursor + text_chunk))
        cursor += text_chunk
        # Each codec token is predicted by the preceding query.
        queries.extend(range(cursor - 1, cursor + speech_chunk - 1))
        cursor += speech_chunk
        text, speech = text[text_chunk:], speech[speech_chunk:]
    pieces.extend((text, task, speech))
    keys.extend(range(cursor, cursor + len(text) + 1))
    # The task token predicts the first remaining frame. The final frame predicts EOS.
    queries.extend(range(keys[-1], keys[-1] + len(speech) + 1))
    return torch.cat(pieces).unsqueeze(0), keys, queries


def load_cosyvoice3_extractor(
    model_path: str | Path,
    *,
    model_weight: str,
    speech_token_size: int,
    text_chunk: int,
    speech_chunk: int,
    device: str,
    dtype: str,
    llm=None,
) -> CosyVoice3Extractor:
    """Load only the CosyVoice3 language model and speech tokenizer."""

    import onnxruntime
    from cosyvoice.llm.llm import CosyVoice3LM, Qwen2Encoder
    from cosyvoice.tokenizer.tokenizer import get_qwen_tokenizer
    from cosyvoice.utils.common import ras_sampling

    model_path = Path(model_path).expanduser().resolve()
    blank_path = model_path / "CosyVoice-BlankEN"
    if llm is None:
        qwen = Qwen2Encoder(str(blank_path))
        llm = CosyVoice3LM(
            llm_input_size=int(qwen.model.config.hidden_size),
            llm_output_size=int(qwen.model.config.hidden_size),
            speech_token_size=int(speech_token_size),
            llm=qwen,
            sampling=partial(ras_sampling, top_p=0.8, top_k=25, win_size=10, tau_r=0.1),
            mix_ratio=[int(text_chunk), int(speech_chunk)],
        )
        weight_path = model_path / model_weight
        llm.load_state_dict(
            torch.load(weight_path, map_location="cpu", weights_only=True), strict=True
        )
        torch_dtype = getattr(torch, dtype)
        llm.to(device=device, dtype=torch_dtype).eval()
    llm.llm.model.config._attn_implementation = "eager"

    tokenizer = get_qwen_tokenizer(
        token_path=str(blank_path),
        skip_special_tokens=True,
        version="cosyvoice3",
    )
    session = onnxruntime.InferenceSession(
        str(model_path / "speech_tokenizer_v3.onnx"),
        providers=["CPUExecutionProvider"],
    )
    return CosyVoice3Extractor(
        llm=llm,
        tokenizer=tokenizer,
        speech_tokenizer_session=session,
        text_chunk=int(text_chunk),
        speech_chunk=int(speech_chunk),
    )


def _extract_speech_tokens(
    extractor: CosyVoice3Extractor,
    waveform: np.ndarray,
    sample_rate: int,
) -> torch.Tensor:
    import whisper

    waveform = resample(waveform, sample_rate, 16_000)
    if waveform.size > 30 * 16_000:
        raise ValueError("CosyVoice3 speech tokenizer supports at most 30 seconds")
    speech = torch.from_numpy(waveform).unsqueeze(0)
    feature = whisper.log_mel_spectrogram(speech, n_mels=128)
    session = extractor.speech_tokenizer_session
    values = session.run(
        None,
        {
            session.get_inputs()[0].name: feature.numpy(),
            session.get_inputs()[1].name: np.asarray([feature.shape[2]], dtype=np.int32),
        },
    )[0]
    return torch.as_tensor(
        values.reshape(-1), dtype=torch.long, device=next(extractor.llm.parameters()).device
    )


@torch.inference_mode()
def build_paired_forward_inputs(
    extractor: CosyVoice3Extractor,
    waveform: np.ndarray,
    sample_rate: int,
    text: str,
    *,
    text_layout: str,
    instruction: str = DEFAULT_INSTRUCTION,
) -> CosyVoice3PairedInputs:
    llm = extractor.llm
    device = next(llm.parameters()).device
    instruction_ids = torch.tensor(
        extractor.tokenizer.encode(instruction), dtype=torch.long, device=device
    )
    text_ids = torch.tensor(extractor.tokenizer.encode(text), dtype=torch.long, device=device)
    speech_ids = _extract_speech_tokens(extractor, waveform, sample_rate)
    if text_ids.numel() == 0 or speech_ids.numel() == 0:
        raise ValueError("CosyVoice3 paired text and speech tokens must be non-empty")
    text_embedding = llm.llm.model.model.embed_tokens
    sos = llm.speech_embedding.weight[llm.sos].reshape(1, -1)
    task = llm.speech_embedding.weight[llm.task_id].reshape(1, -1)
    inputs_embeds, keys, queries = _pack(
        torch.cat((sos, text_embedding(instruction_ids))),
        text_embedding(text_ids),
        task,
        llm.speech_embedding(speech_ids),
        text_layout=text_layout,
        text_chunk=extractor.text_chunk,
        speech_chunk=extractor.speech_chunk,
    )
    raw_tokens = extractor.tokenizer.tokenizer.convert_ids_to_tokens(text_ids.cpu().tolist())
    return CosyVoice3PairedInputs(
        inputs_embeds=inputs_embeds,
        attention_mask=torch.ones(inputs_embeds.shape[:2], dtype=torch.long, device=device),
        text_keys=keys,
        queries=queries,
        tokens=(*tuple(str(token) for token in raw_tokens), COSYVOICE3_TASK_BOUNDARY_TOKEN),
    )


@torch.inference_mode()
def extract_attention(
    extractor: CosyVoice3Extractor,
    waveform: np.ndarray,
    sample_rate: int,
    text: str,
    language: str,
    *,
    text_layout: str,
    selected_heads=None,
) -> ExtractedAttention:
    paired = build_paired_forward_inputs(
        extractor,
        waveform,
        sample_rate,
        text,
        text_layout=text_layout,
    )
    model = extractor.llm.llm.model.model
    capture = TextAttentionCapture(
        queries=paired.queries,
        text_keys=paired.text_keys,
        tokens=paired.tokens if selected_heads is None else (*paired.tokens[:-1], "<tts_eos>"),
    )
    return capture.discrete(model, model.layers, paired, selected_heads)


def load_extractor(weights, model, *, device, dtype, llm=None):
    extractor = load_cosyvoice3_extractor(
        weights.base,
        model_weight=str(weights.selected_weight().relative_to(weights.base.resolve())),
        speech_token_size=model["speech_token_size"],
        text_chunk=model["stream_text_chunk"],
        speech_chunk=model["stream_speech_chunk"],
        device=device,
        dtype=dtype,
        llm=llm,
    )
    return partial(extract_attention, extractor, text_layout=model["input_mode"])
