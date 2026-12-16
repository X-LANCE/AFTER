import torch

from after_tts.models.base import Runtime


class VoxCPMRuntime(Runtime):
    def load(self, weights, inference, device):
        from .weights import load_model

        self.model = load_model(
            weights.base,
            device=device,
            dtype=self.dtype,
        )

    def synthesize(self, task, executor):
        from after_tts.models.voxcpm2.attention import observe_generation

        from .prompt import ContinuationPrompt

        generation = dict(self.inference["generation"])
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
