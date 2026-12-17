"""Speech synthesis and teacher-forced alignment calibration."""

import hashlib
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING

import soundfile as sf
import yaml

from .config import Calibration, Weights, calibration_heads

if TYPE_CHECKING:
    from .runtime.capture import Features


@dataclass(frozen=True)
class VoicePrompt:
    audio: str | Path
    text: str


@dataclass(frozen=True)
class Result:
    audio: object
    sample_rate: int
    features: "Features | None" = None

    def save(self, path):
        sf.write(path, self.audio.numpy(), self.sample_rate)


def checked(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Digest mismatch for {path.name}")
    return path


class TTS:
    @classmethod
    def from_pretrained(
        cls,
        model_id,
        *,
        input_mode="fulltext",
        base=None,
        bundle="weights",
        device="cuda:0",
        repo_root=".",
        wetext=None,
    ):
        """Select a checkpoint and text input mode from the supported models."""
        if input_mode not in {"streaming", "fulltext"}:
            raise ValueError("Unsupported input mode")
        model = cls()
        model.root = Path(bundle).resolve()
        model.repo = Path(repo_root).resolve()
        model.configs = model.repo / "configs"
        if not (model.configs / "models").is_dir():
            model.configs = Path(__file__).with_name("configs")
        for path in (model.configs / "models").glob("*.yaml"):
            spec = model.config("models", path.stem)
            if spec["model_id"] == model_id and spec["input_mode"] == input_mode:
                model.record = spec
                break
        else:
            raise ValueError(f"Unsupported model {model_id!r} with input_mode={input_mode!r}")
        model.profile = model.record["name"]
        model.device = device
        model.base = base
        model.wetext = wetext
        model._checkpoints = {}
        model._lock = RLock()
        return model

    def config(self, group, name):
        return yaml.safe_load((self.configs / group / f"{name}.yaml").read_text())

    @cached_property
    def weights(self):
        base = self.base
        if base is None:
            from huggingface_hub import snapshot_download

            repo = self.record.get("repo", self.record["model_id"])
            base = snapshot_download(repo, revision=self.record["revision"])
        return Weights(Path(base).resolve(strict=True), self.record.get("model_weight"))

    @cached_property
    def hmm(self):
        from .attention_modeling import GMMHMM

        return GMMHMM.load(
            checked(self.root / self.profile / "hmm.json", self.record["hmm_sha256"]),
            device=self.device,
        )

    def checkpoint(self, variant):
        if variant not in self.record["calibration"]:
            raise ValueError(
                f"No {variant} weights for {self.record['model_id']} ({self.record['input_mode']})"
            )
        if variant not in self._checkpoints:
            entry = self.record["calibration"][variant]
            file = checked(
                self.root / self.profile / "calibration" / (variant + ".pt"), entry["sha256"]
            )
            self.replace_checkpoint(variant, file)
        return self._checkpoints[variant]

    def replace_checkpoint(self, variant, path):
        from .calibration.checkpoint import Checkpoint

        with self._lock:
            self._checkpoints[variant] = Checkpoint(path, self.record, self.hmm, variant)

    @cached_property
    def adapter(self):
        from .models import adapter_for

        cfg = self.record
        inference = {
            "generation": cfg["generation"],
            "text_layout": cfg["input_mode"],
            "layout": self.hmm.layout,
            "wetext": self.wetext,
        }
        return adapter_for(cfg["family"], self.repo)(self.weights, inference, device=self.device)

    @cached_property
    def extractor(self):
        from .models import adapter_for

        return adapter_for(self.record["family"], self.repo, extract=True)(
            self.weights,
            self.record,
            device=self.device,
            dtype=self.record.get("extraction_precision", "bfloat16"),
        )

    def generate(
        self,
        text,
        *,
        prompt,
        language="en",
        seed=42,
        aci2=False,
        capture_features=False,
        efficient=False,
        strength=None,
        tau=None,
        evaluation=None,
    ):
        """Synthesize speech, optionally capturing features for calibration replay.

        Capture requires a single segment and eager decoding without ACI 2 control.
        """
        from .aci2 import Controller
        from .runtime.generation import run

        if type(capture_features) is not bool:
            raise TypeError("capture_features must be a boolean")
        if capture_features and (aci2 or efficient):
            raise ValueError("Feature capture requires aci2=False and efficient=False")
        if type(aci2) is not bool or type(efficient) is not bool:
            raise TypeError("aci2 and efficient must be booleans")
        if not aci2 and (strength is not None or tau is not None):
            raise ValueError("strength and tau require aci2=True")
        if efficient and (not self.record["efficient"] or not str(self.device).startswith("cuda")):
            raise ValueError("Efficient generation is unavailable for this profile or device")
        if (
            not isinstance(prompt, VoicePrompt)
            or language not in ("en", "zh")
            or type(seed) is not int
        ):
            raise ValueError("Provide a VoicePrompt, en or zh and an integer seed")
        task = {
            "text": text,
            "prompt_audio": str(prompt.audio),
            "prompt_text": prompt.text,
            "language": language,
            "seed": seed,
        }
        length = {}
        if evaluation:
            length = self.config("evaluation", evaluation + "-" + language)["length_overrides"].get(
                self.record["family"], {}
            )
        with self._lock:
            controller = None
            capture = None
            if aci2 or capture_features:
                preset = self.record["aci2"]
                if capture_features:
                    from .runtime.capture import Capture

                    preset = dict(preset, heads=calibration_heads(self.record), strength=0)
                    capture = Capture(self.record, self.hmm.indices(preset["heads"]), language)
                controller = Controller(
                    self.hmm,
                    heads=preset["heads"],
                    strength=preset["strength"] if strength is None else strength,
                    tau=preset["tau"] if tau is None else tau,
                )
                if efficient and not 0 < controller.config.strength < 1:
                    raise ValueError("Fused decode requires 0 < strength < 1")
                controller.efficient = efficient
            return Result(
                *run(
                    self.adapter,
                    task,
                    controller,
                    efficient=efficient,
                    length=length,
                    capture=capture,
                )
            )

    def align(self, *, text, audio, language=None, calibration=None):
        """Align a complete mono recording with its transcript, offline by default.

        By default, use Mandarin for text with CJK ideographs and English otherwise.
        Each unit has start and end boundaries, both (estimated time, readout time)
        in seconds. Online models simulate a fixed delay on the recorded frames.
        """
        if language is None:
            from .calibration.units import is_cjk

            language = "zh" if any(map(is_cjk, text)) else "en"
        if calibration is None:
            calibration = Calibration.offline()
        if not isinstance(calibration, Calibration):
            raise TypeError("Expected Calibration")
        return self._align(text, audio, language, calibration.variant)

    def _align(self, text, audio, language, variant, *, uncalibrated=False):
        from .calibration.features import features
        from .calibration.readout import timestamps

        with self._lock:
            cp = self.checkpoint(variant)
            wav, rate = sf.read(audio, dtype="float32")
            if wav.ndim != 1:
                raise ValueError("Supply mono audio")
            x = features(self.extractor, cp, wav, rate, text, language)
            return {"units": x["units"], "boundaries": timestamps(cp, x, uncalibrated=uncalibrated)}
