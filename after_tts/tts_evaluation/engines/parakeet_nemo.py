from .base import ASREngine


class Parakeet(ASREngine):
    decoding_fields = frozenset({"language", "strategy", "max_symbols", "external_lm"})
    languages = frozenset({"en"})

    def validate_decoding(self, d):
        if d["strategy"] != "greedy" or d["external_lm"] is not False:
            raise ValueError("Parakeet requires explicit greedy decoding without external LM")

    def transcriber(self, checkpoint, d, device):
        import nemo.collections.asr as nemo_asr
        import torch
        from omegaconf import open_dict

        model = nemo_asr.models.ASRModel.restore_from(
            restore_path=checkpoint, map_location=torch.device(device)
        ).eval()
        decoding = model.cfg.decoding.copy()
        with open_dict(decoding):
            decoding.strategy = d["strategy"]
            decoding.greedy.max_symbols = d["max_symbols"]
        model.change_decoding_strategy(decoding)

        def transcribe(audio):
            result = model.transcribe([str(audio)], batch_size=1)[0]
            return result if isinstance(result, str) else result.text

        return transcribe
