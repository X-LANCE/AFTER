"""Bind one readout and its normalization statistics to an external HMM."""

from functools import cached_property

import torch

from ..attention_modeling.gmm import GaussianMixtureParameters
from ..attention_modeling.transitions import resolve_transition_probabilities
from ..config import calibration_heads
from .model import ScalarAligner


class Checkpoint:
    def __init__(self, path, profile, hmm, variant):
        self.payload = torch.load(path, weights_only=True, map_location="cpu")
        self.config = c = self.payload["config"]
        self.shared_fit = hmm
        self.profile = profile
        self.heads = calibration_heads(profile)
        if (
            c["variant"] != variant
            or c["tts_model_id"] != profile["name"]
            or c["hmm_sha256"] != profile["hmm_sha256"]
            or c["heads"] != hmm.indices(self.heads)
        ):
            raise ValueError("Checkpoint model, fit, variant or head order mismatch")
        stats = self.payload["stats"]
        shape = stats["context_mean"].shape
        if len(shape) != 2 or shape[0] != 4 or stats["context_std"].shape != shape:
            raise ValueError("Expected four context heads")
        fields = ["context"] if variant == "absolute" else ["context", "anchor", "spread"]
        for key in fields:
            if key != "context" and any(
                stats[key + suffix].shape != (4,) for suffix in ("_mean", "_std")
            ):
                raise ValueError("Expected statistics for four heads")
            if (
                not torch.isfinite(stats[key + "_mean"]).all()
                or not torch.isfinite(stats[key + "_std"]).all()
                or not (stats[key + "_std"] > 0).all()
            ):
                raise ValueError("Invalid calibration statistics")
        with torch.random.fork_rng(devices=[]):
            self.net = self.new_network().eval().requires_grad_(False)
        self.net.load_state_dict(self.payload["model"], strict=True)
        if not all(torch.isfinite(t).all() for t in self.net.parameters()):
            raise ValueError("Invalid recurrent weights")

    def new_network(self):
        variant = self.config["variant"]
        return ScalarAligner(
            self.payload["stats"]["context_mean"].shape[-1],
            int(variant[-1]) if variant.startswith("online-") else 0,
            absolute=variant == "absolute",
            bidirectional=variant == "offline",
        )

    @cached_property
    def feature_model(self):
        heads = self.config["heads"]
        values = {
            k: ([v[i] for i in heads] if isinstance(v, list) else v)
            for k, v in self.shared_fit.parameters.items()
        }
        return GaussianMixtureParameters.from_export(
            values, heads=4, sigma_floor=self.shared_fit.sigma_floor
        )

    @cached_property
    def feature_transitions(self):
        return resolve_transition_probabilities(
            self.feature_model.transition_probabilities,
            probabilities=self.profile.get("calibration_transition"),
        )
