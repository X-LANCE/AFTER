from ..audio_windows import WINDOW_DEFINITION, reduce_windows, window_ranges
from .wavlm import WavLM


class WindowedWavLM(WavLM):
    def validate(self, semantics):
        super().validate(semantics)
        if semantics.get("metric_definition") != WINDOW_DEFINITION:
            raise ValueError("Windowed WavLM requires complete audio and the declared window rule")

    def load(self, weights, semantics, device):
        import torch

        from ..wavlm import WavLMSimilarity, load_audio

        scorer = WavLMSimilarity(
            upstream_checkpoint=weights["upstream"],
            speaker_checkpoint=weights["speaker"],
            device=device,
        )

        def evaluate(task, audio):
            waveform = load_audio(audio)
            reference = load_audio(task["prompt_audio"]).to(scorer.device)
            windows = []
            with torch.inference_mode():
                reference_embedding = scorer.model(reference)
                for start, end in window_ranges(waveform.shape[-1], 16000):
                    score = scorer.similarity(
                        waveform[:, start:end].to(scorer.device), reference_embedding
                    )
                    windows.append({"start_sample": start, "end_sample": end, "score": score})
            count = waveform.shape[-1]
            return {
                "similarity": reduce_windows(windows, count),
                "windows": windows,
                "audio_samples": count,
                "sample_rate": 16000,
            }

        return evaluate
