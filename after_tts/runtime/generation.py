"""Compose a loaded SDK, optional attention control and request-local sampling."""

import random
from contextlib import contextmanager
from copy import copy

import numpy as np
import torch

from ..aci2.attention import AttentionExecutor
from ..aci2.eager import EagerBackend
from ..aci2.sdpa import SDPABackend


@contextmanager
def isolated_rng():
    """Restore caller random streams after synthesis."""
    py, np_state = random.getstate(), np.random.get_state()
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_initialized() else []
    try:
        with torch.random.fork_rng(devices=devices):
            yield
    finally:
        random.setstate(py)
        np.random.set_state(np_state)


@isolated_rng()
@torch.inference_mode()
def run(adapter, task, controller, *, efficient, length, capture=None):
    # Never edit shared adapter settings or retain request state on SDK objects.
    request = copy(adapter)
    request.inference = dict(
        adapter.inference, generation={**adapter.inference["generation"], **length}
    )
    backend = SDPABackend() if efficient and controller is None else EagerBackend()
    seed = task["seed"]
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    executor = AttentionExecutor(backend, controller, capture=capture)
    waveform, rate = request.synthesize(task, executor)
    if efficient and controller and controller.decode_kernel is None:
        raise RuntimeError("Request ended without entering fused decode")
    audio = torch.as_tensor(waveform).reshape(-1)
    if not audio.numel() or not torch.isfinite(audio).all() or rate <= 0:
        raise ValueError("Invalid generated audio")
    features = capture.finish(audio.numel() / rate) if capture is not None else None
    return audio.cpu(), rate, features
