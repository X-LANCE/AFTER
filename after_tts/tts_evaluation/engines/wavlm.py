from .base import EvaluatorEngine


class WavLM(EvaluatorEngine):
    def validate(self, semantics):
        if (
            semantics["normalization"]
            != {"mono": True, "resample_hz": 16000, "trim_silence": False}
            or semantics["decoding"] is not None
        ):
            raise ValueError("WavLM requires untrimmed mono audio at 16 kHz")

    def load(self, weights, semantics, device):
        from ..wavlm import WavLMSimilarity

        scorer = WavLMSimilarity(
            upstream_checkpoint=weights["upstream"],
            speaker_checkpoint=weights["speaker"],
            device=device,
        )
        return lambda task, audio: {"similarity": scorer(audio, task["prompt_audio"])}
