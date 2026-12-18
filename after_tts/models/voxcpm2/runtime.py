from functools import cached_property, partial

import torch

from after_tts.models.base import Runtime


class VoxCPMRuntime(Runtime):
    @cached_property
    def model(self):
        from .weights import load_model

        return load_model(self.weights.base, device=self.device, dtype=self.dtype)

    def extractor(self):
        from .extraction import extract_attention

        return partial(extract_attention, self.model)

    def synthesize(self, task, executor, generation):
        from after_tts.models.voxcpm2.attention import observe_generation

        from .prompt import ContinuationPrompt

        prompt = ContinuationPrompt(self.model, task, track=executor.controller is not None)
        generation.pop("precision")
        context = observe_generation(
            self.model,
            executor,
            prompt=prompt,
        )
        with context:
            waveform = self.model.generate(
                target_text=task["text"],
                **prompt.arguments,
                retry_badcase=False,
                seed=task["seed"],
                **generation,
            )
        waveform, rate = torch.as_tensor(waveform).squeeze(), int(self.model.sample_rate)
        return waveform, rate
