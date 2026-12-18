from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class QwenPromptBundle:
    inputs_embeds: torch.Tensor
    attention_mask: torch.Tensor
    trailing_text_hidden: torch.Tensor
    tts_pad_embed: torch.Tensor
    text_start: int
    text_end: int
    ref_code: torch.Tensor | None
    prompt_text_start: int | None = None
    prompt_audio_start: int | None = None
    target_ids: torch.Tensor | None = None

    def control_coordinates(self):
        start, queries, last_state = self.text_start, range(0), None
        if self.prompt_text_start is not None:
            start = self.prompt_text_start
            queries = range(self.prompt_audio_start, self.inputs_embeds.shape[1] - 1)
            last_state = self.text_start - start - 1
        return {
            "text_start": start,
            "text_end": self.text_end,
            "prompt_queries": queries,
            "last_state": last_state,
        }


def _as_int_tensor(values: list[int], like: torch.Tensor) -> torch.Tensor:
    return torch.tensor([values], device=like.device, dtype=like.dtype)


def text_codec_prefix(model, talker, input_id: torch.Tensor, language_id, speaker_embed):
    special = torch.tensor(
        [
            [
                model.config.tts_bos_token_id,
                model.config.tts_eos_token_id,
                model.config.tts_pad_token_id,
            ]
        ],
        device=talker.device,
        dtype=input_id.dtype,
    )
    tts_bos_embed, tts_eos_embed, tts_pad_embed = talker.text_projection(
        talker.get_text_embeddings()(special)
    ).chunk(3, dim=1)
    if language_id is None:
        codec_prefill = [
            model.config.talker_config.codec_nothink_id,
            model.config.talker_config.codec_think_bos_id,
            model.config.talker_config.codec_think_eos_id,
        ]
    else:
        codec_prefill = [
            model.config.talker_config.codec_think_id,
            model.config.talker_config.codec_think_bos_id,
            language_id,
            model.config.talker_config.codec_think_eos_id,
        ]
    codec_embed_0 = talker.get_input_embeddings()(_as_int_tensor(codec_prefill, input_id))
    codec_embed_1 = talker.get_input_embeddings()(
        _as_int_tensor(
            [
                model.config.talker_config.codec_pad_id,
                model.config.talker_config.codec_bos_id,
            ],
            input_id,
        )
    )
    codec_embed = torch.cat([codec_embed_0, speaker_embed.view(1, 1, -1), codec_embed_1], dim=1)
    role = talker.text_projection(talker.get_text_embeddings()(input_id[:, :3]))
    codec_prefix = (
        torch.cat((tts_pad_embed.expand(-1, codec_embed.shape[1] - 2, -1), tts_bos_embed), dim=1)
        + codec_embed[:, :-1]
    )
    return torch.cat((role, codec_prefix), dim=1), tts_eos_embed, tts_pad_embed


def build_voice_clone_prompt(
    wrapper,
    *,
    text: str,
    language: str,
    ref_audio: str,
    ref_text: str,
    non_streaming_mode: bool = True,
) -> QwenPromptBundle:
    """Build conditioning with the official Qwen Base ICL layout."""

    model = wrapper.model
    talker = model.talker
    prompt_item = wrapper.create_voice_clone_prompt(
        ref_audio=ref_audio,
        ref_text=ref_text,
        x_vector_only_mode=False,
    )[0]
    voice_prompt = wrapper._prompt_items_to_voice_clone_prompt([prompt_item])
    speaker_embed = model.generate_speaker_prompt(voice_prompt)[0]
    ref_code = voice_prompt["ref_code"][0].to(talker.device)
    ref_id = wrapper._tokenize_texts([wrapper._build_ref_text(ref_text)])[0]
    speaker_embed = speaker_embed.to(dtype=talker.get_input_embeddings().weight.dtype)
    input_id = wrapper._tokenize_texts([wrapper._build_assistant_text(text)])[0]

    language_id = model.config.talker_config.codec_language_id[language.lower()]
    prefix, tts_eos_embed, tts_pad_embed = text_codec_prefix(
        model, talker, input_id, language_id, speaker_embed
    )
    icl, trailing = model.generate_icl_prompt(
        text_id=input_id[:, 3:-5],
        ref_id=ref_id[:, 3:-2],
        ref_code=ref_code,
        tts_pad_embed=tts_pad_embed,
        tts_eos_embed=tts_eos_embed,
        non_streaming_mode=non_streaming_mode,
    )
    inputs = torch.cat((prefix, icl), dim=1)
    text_start = prefix.shape[1] + ref_id[:, 3:-2].shape[1]
    text_end = text_start + input_id[:, 3:-5].shape[1] + 1
    return QwenPromptBundle(
        inputs_embeds=inputs,
        attention_mask=torch.ones(inputs.shape[:2], dtype=torch.long, device=inputs.device),
        trailing_text_hidden=trailing,
        tts_pad_embed=tts_pad_embed,
        text_start=int(text_start),
        text_end=int(text_end),
        ref_code=ref_code,
        target_ids=input_id[0, 3:-5],
        prompt_text_start=int(prefix.shape[1]),
        prompt_audio_start=int(text_end if non_streaming_mode else prefix.shape[1]),
    )


def generated_code_rows(output) -> torch.Tensor:
    """Return full codebook rows fed back during generation, excluding the final action."""

    rows = [hidden[-1] for hidden in output.hidden_states if hidden[-1] is not None]
    if not rows:
        sequence = output.sequences
        return torch.empty((sequence.shape[0], 0, 0), dtype=sequence.dtype, device=sequence.device)
    return torch.stack(rows, dim=1)


def generate_output(
    wrapper,
    prompt: QwenPromptBundle,
    *,
    executor,
    **generation_kwargs,
):
    from .attention import install_attention

    generation_kwargs.pop("precision", None)
    executor.reset()
    generation_kwargs = wrapper._merge_generate_kwargs(**generation_kwargs)
    generation_kwargs["min_new_tokens"] = min(2, generation_kwargs["max_new_tokens"])
    with (
        install_attention(
            wrapper.model.talker,
            executor,
            **prompt.control_coordinates(),
        ),
    ):
        return wrapper.model.talker.generate(
            inputs_embeds=prompt.inputs_embeds,
            attention_mask=prompt.attention_mask,
            trailing_text_hidden=prompt.trailing_text_hidden,
            tts_pad_embed=prompt.tts_pad_embed,
            eos_token_id=wrapper.model.config.talker_config.codec_eos_token_id,
            suppress_tokens=_suppressed_tokens(wrapper.model.talker),
            output_hidden_states=True,
            return_dict_in_generate=True,
            **generation_kwargs,
        )


def generate_codes(wrapper, prompt: QwenPromptBundle, *, executor, **generation_kwargs):
    output = generate_output(wrapper, prompt, executor=executor, **generation_kwargs)
    codes = generated_code_rows(output)
    if codes.shape[1] == 0:
        result = [codes[index] for index in range(codes.shape[0])]
    else:
        first = codes[:, :, 0]
        stop = first == wrapper.model.config.talker_config.codec_eos_token_id
        indices = stop.int().argmax(dim=1)
        lengths = torch.where(stop.any(dim=1), indices, torch.full_like(indices, codes.shape[1]))
        result = [codes[index, :length] for index, length in enumerate(lengths)]
    return result


def decode_codes(
    wrapper, prompt: QwenPromptBundle, codes: list[torch.Tensor]
) -> tuple[torch.Tensor, int]:
    if prompt.ref_code is None:
        raise ValueError("voice-clone decoding requires ref_code")
    combined = [torch.cat((prompt.ref_code.to(code.device), code), dim=0) for code in codes]
    wavs, sample_rate = wrapper.model.speech_tokenizer.decode(
        [{"audio_codes": code} for code in combined]
    )
    total = combined[0].shape[0]
    samples_per_step = wrapper.model.speech_tokenizer.get_decode_upsample_rate()
    if wavs[0].shape[0] != total * samples_per_step:
        raise ValueError("decoded PCM length differs from codec frame metadata")
    cut = int(prompt.ref_code.shape[0]) * samples_per_step
    return torch.as_tensor(wavs[0][cut:]), int(sample_rate)


def _suppressed_tokens(talker) -> list[int]:
    config = talker.config
    return [
        index
        for index in range(config.vocab_size - 1024, config.vocab_size)
        if index != config.codec_eos_token_id
    ]
