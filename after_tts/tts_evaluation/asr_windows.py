"""Transcribe complete fixed audio windows before any text scoring."""

from pathlib import Path
from tempfile import TemporaryDirectory


def ranges(samples, sample_rate, seconds):
    if any(type(value) is not int or value <= 0 for value in (samples, sample_rate, seconds)):
        raise ValueError(
            "Positive integer audio length, sample rate and ASR window seconds required"
        )
    width = sample_rate * seconds
    return [(start, min(start + width, samples)) for start in range(0, samples, width)]


def join_transcripts(windows, language):
    separator = " " if language == "en" else ""
    return separator.join(window["hypothesis"].strip() for window in windows)


def transcribe_windows(audio, transcribe, *, seconds, language):
    import numpy as np
    import soundfile as sf

    waveform, rate = sf.read(audio, dtype="float32", always_2d=True)
    boundaries = ranges(len(waveform), rate, seconds)
    if not np.isfinite(waveform).all():
        raise ValueError("ASR requires finite audio samples")
    windows = []
    with TemporaryDirectory(prefix="aftertts-asr-") as directory:
        path = Path(directory) / "window.wav"
        for start, end in boundaries:
            # FLOAT preserves the decoded samples, including very short tails.
            sf.write(path, waveform[start:end], rate, subtype="FLOAT")
            hypothesis = transcribe(path)
            if not isinstance(hypothesis, str):
                raise TypeError("ASR window transcript must be a string")
            windows.append({"start_sample": start, "end_sample": end, "hypothesis": hypothesis})
    return {
        "hypothesis": join_transcripts(windows, language),
        "transcript_windows": windows,
        "audio_samples": len(waveform),
        "sample_rate": rate,
    }
