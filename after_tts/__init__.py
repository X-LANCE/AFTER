"""Load the speech API only when requested."""

__all__ = ["TTS", "Calibration", "VoicePrompt"]


def __getattr__(name):
    if name in __all__:
        from . import api

        return getattr(api, name)
    raise AttributeError(name)
