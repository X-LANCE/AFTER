"""Official dots.tts continuous AR generation with LLM-only ACI2 control."""

from __future__ import annotations

from functools import cached_property, partial

import torch

from after_tts.models.base import Runtime


class DotsRuntime(Runtime):
    @cached_property
    def backbone(self):
        from .extraction import load_dots_extractor

        return load_dots_extractor(self.weights.base, device=self.device, dtype=self.precision)

    def extractor(self):
        from .extraction import extract_attention

        return partial(extract_attention, self.backbone)

    def prepare_generation(self, layout):
        device = self.device
        # The official runtime selects bare `cuda`, so bind this worker's
        # current device before it constructs and moves the model.
        if torch.device(device).type != "cuda" or torch.device(device).index is None:
            raise ValueError("dots.tts requires an indexed CUDA device")
        from dots_tts.runtime import DotsTtsRuntime as RuntimeClass

        options = self.profile["generation"]
        with torch.cuda.device(device):
            self.model = RuntimeClass(
                self.backbone.model,
                self.weights.base,
                precision=self.precision,
                optimize=False,
                max_generate_length=options["max_generate_length"],
                warmup_on_optimize=False,
            )
        core = self.model.model.core
        if (
            core.llm.config.num_hidden_layers != layout["num_layers"]
            or core.llm.config.num_attention_heads != layout["heads_per_layer"]
            or core.llm.config.num_key_value_heads != 2
        ):
            raise ValueError("dots.tts checkpoint LLM layout differs from native model identity")
        if core.mode != "flow_matching":
            raise ValueError("dots.tts Base/SOAR comparison requires flow matching")
        actual_backend = core.llm.config._attn_implementation
        if actual_backend != "sdpa":
            raise ValueError("dots.tts attention adapter requires SDK loading with sdpa")

    def synthesize(self, task, executor, generation):
        with torch.cuda.device(self.device):
            return self._synthesize(task, executor, generation)

    def _synthesize(self, task, executor, options):
        from .attention import install_online_attention, text_spans

        prompt_audio = str(task["prompt_audio"])
        prompt_text = task["prompt_text"]
        arguments = {
            "text": task["text"],
            "prompt_audio_path": prompt_audio,
            "prompt_text": prompt_text,
            "language": None,
            "template_name": "tts",
            "normalize_text": options["normalize_text"],
        }
        runtime = self.model
        prepared = runtime._prepare_inputs(**arguments)
        prompt_start, start, end = text_spans(
            runtime.model.tokenizer,
            prepared["generation_schedule"],
            prompt_text=prepared["prompt_text"],
            text=prepared["text"],
            capture=executor.capture,
        )
        original_prepare = runtime._prepare_inputs

        def use_prepared(**kwargs):
            if kwargs != arguments:
                raise ValueError("dots.tts generation inputs changed after span binding")
            return prepared

        runtime._prepare_inputs = use_prepared

        context = install_online_attention(
            runtime.model,
            executor,
            prompt_start=prompt_start,
            text_start=start,
            text_end=end,
        )
        try:
            with context:
                result = runtime.generate(
                    **arguments,
                    speaker_scale=options["speaker_scale"],
                    ode_method=options["ode_method"],
                    num_steps=options["num_steps"],
                    guidance_scale=options["guidance_scale"],
                )
                waveform = result["audio"]
                sample_rate = int(result["sample_rate"])
        finally:
            runtime._prepare_inputs = original_prepare
        return waveform, sample_rate
