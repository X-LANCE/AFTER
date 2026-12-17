from after_tts.models.base import Runtime


class QwenRuntime(Runtime):
    def load(self, weights, inference, device):
        from .weights import load_model

        self.model = load_model(
            weights.base,
            device=device,
            dtype=self.dtype,
        )

        self.model.model.talker.code_predictor.set_attn_implementation("sdpa")

    def synthesize(self, task, executor):
        from after_tts.models.qwen3_tts.generation import (
            build_voice_clone_prompt,
            decode_codes,
            generate_codes,
        )

        model, config = self.model, self.inference
        language = {"en": "English", "zh": "Chinese"}[task["language"]]
        arguments = {
            "text": task["text"],
            "language": language,
            "ref_audio": str(task["prompt_audio"]),
            "ref_text": task["prompt_text"],
            "non_streaming_mode": config["text_layout"] == "fulltext",
        }
        prompt = build_voice_clone_prompt(model, **arguments)
        codes = generate_codes(
            model,
            prompt,
            executor=executor,
            **config["generation"],
        )
        if executor.capture is not None:
            tokens = model.processor.tokenizer.convert_ids_to_tokens(prompt.target_ids.tolist())
            executor.capture.begin(
                task["text"], tokens + ["<tts_eos>"], prompt.text_start - prompt.prompt_text_start
            )
            executor.capture.frames = range(len(codes[0]))
        return decode_codes(model, prompt, codes)
