from functools import cached_property, partial

from after_tts.models.base import Runtime


class QwenRuntime(Runtime):
    @cached_property
    def model(self):
        from .weights import load_model

        wrapper = load_model(self.weights.base, device=self.device, dtype=self.dtype)
        wrapper.model.talker.code_predictor.set_attn_implementation("sdpa")
        return wrapper

    def extractor(self):
        from .extraction import extract_attention

        return partial(extract_attention, self.model, text_layout=self.profile["input_mode"])

    def synthesize(self, task, executor, generation):
        from after_tts.models.qwen3_tts.generation import (
            build_voice_clone_prompt,
            decode_codes,
            generate_codes,
        )

        model = self.model
        language = {"en": "English", "zh": "Chinese"}[task["language"]]
        arguments = {
            "text": task["text"],
            "language": language,
            "ref_audio": str(task["prompt_audio"]),
            "ref_text": task["prompt_text"],
            "non_streaming_mode": self.profile["input_mode"] == "fulltext",
        }
        prompt = build_voice_clone_prompt(model, **arguments)
        codes = generate_codes(
            model,
            prompt,
            executor=executor,
            **generation,
        )
        if executor.capture is not None:
            tokens = model.processor.tokenizer.convert_ids_to_tokens(prompt.target_ids.tolist())
            executor.capture.begin(
                task["text"], tokens + ["<tts_eos>"], prompt.text_start - prompt.prompt_text_start
            )
            executor.capture.frames = range(len(codes[0]))
        return decode_codes(model, prompt, codes)
