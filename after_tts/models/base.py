"""Generate one TTS sample from resolved weights, inference parameters and HMM control."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch


class Runtime(ABC):
    def __init__(self, weights, inference, *, device):
        self.inference = inference
        self.device = device
        self.precision = inference["generation"]["precision"]
        self.dtype = getattr(torch, self.precision)
        self.load(weights, inference, device)

    @abstractmethod
    def load(self, weights, inference, device): ...

    @abstractmethod
    def synthesize(self, task, executor): ...
