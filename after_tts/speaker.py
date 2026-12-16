import hashlib
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace


def speaker_encoder(upstream):
    """Use the pinned upstream ECAPA implementation with local S3PRL features."""
    import os
    from unittest.mock import patch

    path = (
        Path(os.environ["UNISPEECH_ROOT"]) / "downstreams/speaker_verification/models/ecapa_tdnn.py"
    )
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != "9571bb524980c1447d64c4fadaa31a4772d0ca1e9864d523c091ed600ff134e6"
    ):
        raise ValueError("Unexpected UniSpeech ECAPA implementation")
    spec = importlib.util.spec_from_file_location("after_tts.ecapa_tdnn", path)
    module = importlib.util.module_from_spec(spec)
    # The upstream module imports its feature provider from a relative utils module.
    with patch.dict(
        sys.modules, {"after_tts.utils": SimpleNamespace(UpstreamExpert=lambda _: upstream)}
    ):
        spec.loader.exec_module(module)
    return module.ECAPA_TDNN_SMALL(1024, feat_type="wavlm_large", config_path="local")
