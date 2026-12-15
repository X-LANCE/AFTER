from .base import ASREngine


class Paraformer(ASREngine):
    decoding_fields = frozenset({"language", "batch_size_s"})
    languages = frozenset({"zh"})

    def validate_decoding(self, d):
        if type(d["batch_size_s"]) not in (int, float) or d["batch_size_s"] <= 0:
            raise ValueError("Positive Paraformer batch_size_s required")

    def transcriber(self, checkpoint, d, device):
        import zhconv
        from funasr import AutoModel

        model = AutoModel(model=checkpoint, device=device, disable_update=True)
        transcribe = lambda audio: zhconv.convert(
            model.generate(input=str(audio), batch_size_s=d["batch_size_s"])[0]["text"], "zh-cn"
        )
        return transcribe
