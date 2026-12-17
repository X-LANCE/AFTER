"""Timestamp readout in speech frames, independent of input text layout."""

from dataclasses import dataclass
from pathlib import Path


def calibration_heads(profile):
    """The first four ACI 2 heads, in checkpoint order."""
    return profile["aci2"]["heads"][:4]


@dataclass(frozen=True)
class Calibration:
    lookahead: int | None
    _absolute: bool = False

    def __post_init__(self):
        if self._absolute and self.lookahead != 0:
            raise ValueError("Absolute uses zero lookahead")
        if self.lookahead is not None and (
            type(self.lookahead) is not int or self.lookahead not in (0, 1, 2)
        ):
            raise ValueError("Online lookahead must be 0, 1 or 2 speech frames")

    @classmethod
    def online(cls, lookahead=0):
        if lookahead is None:
            raise ValueError("Specify an online lookahead in speech frames")
        return cls(lookahead)

    @classmethod
    def offline(cls):
        return cls(None)

    @classmethod
    def absolute(cls):
        return cls(0, _absolute=True)

    @property
    def variant(self):
        if self._absolute:
            return "absolute"
        return "offline" if self.lookahead is None else f"online-{self.lookahead}"

    @classmethod
    def from_mapping(cls, value):
        if not isinstance(value, dict):
            raise TypeError("Calibration requires a mapping with mode and optional lookahead")
        if value == {"mode": "absolute"}:
            return cls.absolute()
        if value == {"mode": "offline"}:
            return cls.offline()
        if value.get("mode") == "online" and set(value) <= {"mode", "lookahead"}:
            return cls.online(value.get("lookahead", 0))
        raise ValueError(
            "Use mode online with lookahead 0, 1 or 2, or offline/absolute without lookahead"
        )


@dataclass(frozen=True)
class Weights:
    base: Path
    model_weight: str | None = None

    def selected_weight(self):
        if self.model_weight not in {"llm.pt", "llm.rl.pt"}:
            raise ValueError("Unexpected CosyVoice3 weight name")
        logical = self.base / self.model_weight
        path = logical.resolve(strict=True)
        # Hub snapshots use links into their own repository's sibling blobs directory.
        repo = self.base.parent.parent
        hub_blob = (
            self.base.parent.name == "snapshots"
            and repo.name.startswith("models--")
            and path.parent == repo / "blobs"
        )
        if not path.is_file() or not (path.is_relative_to(self.base) or hub_blob):
            raise ValueError("Model file escapes base")
        return logical
