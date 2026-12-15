"""Official NISQA-TTS inference from the scorer environment's pinned source."""

import tempfile
from contextlib import nullcontext
from pathlib import Path

from ..audio_windows import WINDOW_DEFINITION, reduce_windows, window_ranges
from .base import EvaluatorEngine


class NISQA(EvaluatorEngine):
    def validate(self, semantics):
        if (
            semantics["normalization"] != {"mono": True, "resample": "checkpoint"}
            or semantics["decoding"] is not None
            or semantics.get("metric_definition") != WINDOW_DEFINITION
        ):
            raise ValueError("NISQA-TTS requires checkpoint preprocessing and complete windows")

    def load(self, weights, semantics, device):
        import numpy as np
        import pandas as pd
        import soundfile as sf
        import torch
        from nisqa.NISQA_model import nisqaModel

        selected_device = torch.device(device)
        if selected_device.type not in {"cpu", "cuda"}:
            raise ValueError("NISQA supports CPU or CUDA")
        model = None

        def evaluate(task, audio):
            nonlocal model
            waveform, rate = sf.read(audio, dtype="float32", always_2d=False)
            if waveform.ndim != 1 or waveform.size == 0 or not np.isfinite(waveform).all():
                raise ValueError("NISQA requires nonempty finite mono audio")
            ranges = window_ranges(len(waveform), rate)
            context = (
                torch.cuda.device(selected_device)
                if selected_device.type == "cuda"
                else nullcontext()
            )
            with tempfile.TemporaryDirectory(prefix="aftertts-nisqa-") as temporary, context:
                root = Path(temporary)
                files = []
                for index, (start, end) in enumerate(ranges):
                    name = f"{index:06d}.wav"
                    sf.write(root / name, waveform[start:end], rate, subtype="FLOAT")
                    files.append(name)
                pd.DataFrame({"deg": files}).to_csv(root / "windows.csv", index=False)
                args = {
                    "mode": "predict_csv",
                    "pretrained_model": str(weights["checkpoint"]),
                    "data_dir": str(root),
                    "csv_file": "windows.csv",
                    "csv_deg": "deg",
                    "output_dir": None,
                    "tr_bs_val": 8,
                    "tr_num_workers": 0,
                    "ms_channel": None,
                    "tr_device": selected_device.type,
                    "tr_parallel": False,
                }
                if model is None:
                    model = nisqaModel(args)
                else:
                    model.args.update(args)
                    model._loadDatasets()
                predictions = model.predict()
                if (
                    list(predictions["deg"]) != files
                    or "mos_pred" not in predictions
                    or len(predictions) != len(ranges)
                ):
                    raise ValueError("NISQA did not return the exact ordered window population")
                windows = [
                    {"start_sample": start, "end_sample": end, "score": float(score)}
                    for (start, end), score in zip(ranges, predictions["mos_pred"])
                ]
            return {
                "quality": reduce_windows(windows, len(waveform)),
                "windows": windows,
                "audio_samples": len(waveform),
                "sample_rate": rate,
            }

        return evaluate
