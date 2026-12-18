"""One model instance per TTS object, shared across synthesis and extraction."""

from abc import ABC, abstractmethod

import torch


class Runtime(ABC):
    def __init__(self, weights, profile, *, device, wetext):
        self.weights = weights
        self.profile = profile
        self.device = device
        self.wetext = wetext
        self.precision = profile["generation"]["precision"]
        self.dtype = getattr(torch, self.precision)

    def prepare_generation(self, layout):
        """Warm the shared SDK before request seeding."""
        return self.model

    @abstractmethod
    def extractor(self): ...

    @abstractmethod
    def synthesize(self, task, executor, generation): ...
