from .base import ASREngine


class Whisper(ASREngine):
    decoding_fields = frozenset({"language", "dtype", "generation"})
    languages = frozenset({"en"})

    def validate_decoding(self, d):
        if not isinstance(d["generation"], dict):
            raise TypeError("Whisper generation settings must be an object")

    def transcriber(self, checkpoint, d, device):
        import numpy as np
        import soundfile as sf
        import torch
        from scipy import signal
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        processor = WhisperProcessor.from_pretrained(checkpoint, local_files_only=True)
        model = (
            WhisperForConditionalGeneration.from_pretrained(
                checkpoint, torch_dtype=getattr(torch, d["dtype"]), local_files_only=True
            )
            .to(device)
            .eval()
        )

        def transcribe(audio):
            wav, sr = sf.read(audio)
            if wav.ndim > 1:
                wav = np.mean(wav, axis=-1)
            if sr != 16000:
                wav = signal.resample(wav, int(len(wav) * 16000 / sr))
            features = processor(wav, sampling_rate=16000, return_tensors="pt").input_features.to(
                device=device, dtype=model.dtype
            )
            forced = processor.get_decoder_prompt_ids(language="english", task="transcribe")
            with torch.inference_mode():
                ids = model.generate(features, forced_decoder_ids=forced, **d["generation"])
            return processor.batch_decode(ids, skip_special_tokens=True)[0]

        return transcribe
