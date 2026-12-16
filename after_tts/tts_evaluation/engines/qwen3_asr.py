from .base import ASREngine


class Qwen3ASR(ASREngine):
    decoding_fields = frozenset({"language", "dtype", "max_inference_batch_size", "max_new_tokens"})
    languages = frozenset({"en", "zh"})

    def transcriber(self, checkpoint, d, device):
        import torch
        from qwen_asr import Qwen3ASRModel

        model = Qwen3ASRModel.from_pretrained(
            checkpoint,
            dtype=getattr(torch, d["dtype"]),
            device_map=device,
            max_inference_batch_size=d["max_inference_batch_size"],
            max_new_tokens=d["max_new_tokens"],
        )
        transcribe = lambda audio: (
            model.transcribe(
                audio=str(audio), language={"en": "English", "zh": "Chinese"}[d["language"]]
            )[0].text
        )
        return transcribe
