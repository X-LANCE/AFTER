"""WavLM speaker similarity with explicit local weights and preprocessing."""

from pathlib import Path

import numpy as np
import torch


def load_audio(path: str | Path) -> torch.Tensor:
    import librosa
    from torchaudio.transforms import Resample

    audio, sample_rate = librosa.load(str(path), sr=None, mono=False)
    # Generated speech and reference prompts must use the same channel convention.
    if audio.ndim != 1:
        raise ValueError(f"WavLM requires mono audio: {path}")
    if audio.size == 0 or not np.isfinite(audio).all():
        raise ValueError(f"WavLM requires nonempty finite audio: {path}")
    waveform = torch.from_numpy(audio).unsqueeze(0)
    if sample_rate != 16000:
        waveform = Resample(sample_rate, 16000)(waveform)
    return waveform


class WavLMSimilarity:
    def __init__(
        self,
        *,
        upstream_checkpoint: str | Path,
        speaker_checkpoint: str | Path,
        device: str = "cuda:0",
    ):
        from s3prl.upstream.wavlm.expert import UpstreamExpert

        from ..speaker import speaker_encoder as WavLMSpeakerEncoder

        for path in (upstream_checkpoint, speaker_checkpoint):
            if not Path(path).is_absolute() or not Path(path).is_file():
                raise ValueError(f"WavLM weights must be explicit local files: {path}")
        upstream = UpstreamExpert(str(upstream_checkpoint))
        self.model = WavLMSpeakerEncoder(upstream)
        state = torch.load(speaker_checkpoint, map_location="cpu", weights_only=True)
        # The released speaker checkpoint includes its training-only classifier.
        # All embedding-network weights still undergo strict key/shape validation.
        embedding_state = dict(state["model"])
        embedding_state.pop("loss_calculator.projection.weight", None)
        self.model.load_state_dict(embedding_state, strict=True)
        self.device = torch.device(device)
        self.model.to(self.device).eval()

    def similarity(self, generated: torch.Tensor, reference_embedding: torch.Tensor) -> float:
        if not torch.isfinite(reference_embedding).all():
            raise ValueError("WavLM returned nonfinite reference embedding")
        # WavLM needs 400 samples for one frame and 320 for each further frame.
        # The speaker encoder's InstanceNorm requires at least two frames.
        if generated.shape[-1] < 720:
            return 0.0
        score = torch.nn.functional.cosine_similarity(self.model(generated), reference_embedding)
        if not torch.isfinite(score).all():
            raise ValueError("WavLM returned nonfinite similarity")
        return float(score.item())

    def __call__(self, generated: str | Path, reference: str | Path) -> float:
        first = load_audio(generated).to(self.device)
        second = load_audio(reference).to(self.device)
        with torch.inference_mode():
            return self.similarity(first, self.model(second))
