"""Resolve one local upstream SDK for generation and extraction."""

import sys
from importlib import import_module, util
from pathlib import Path

_FAMILIES = {
    "qwen3_tts": ("QwenRuntime", {"qwen_tts": "Qwen3-TTS"}),
    "cosyvoice3": (
        "CosyVoiceRuntime",
        {"cosyvoice": "CosyVoice", "matcha": "CosyVoice/third_party/Matcha-TTS"},
    ),
    "voxcpm2": ("VoxCPMRuntime", {"voxcpm": "VoxCPM/src"}),
    "dots_tts": ("DotsRuntime", {"dots_tts": "dots.tts/src"}),
}


def adapter_for(family, repo, *, extract=False):
    name, packages = _FAMILIES[family]
    for module, folder in packages.items():
        root = repo / "third_party" / folder
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        spec = util.find_spec(module)
        expected = root / module / "__init__.py"
        if not spec or not spec.origin or Path(spec.origin).resolve() != expected.resolve():
            raise ImportError(f"Initialize the pinned submodule for {module} under {root}")
    if extract:
        return import_module(f".{family}.extraction", __name__).load_extractor
    return getattr(import_module(f".{family}.runtime", __name__), name)
