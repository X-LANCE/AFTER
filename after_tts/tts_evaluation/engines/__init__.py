"""Fixed evaluator dispatch, with lazy optional dependencies inside implementations."""

from .nisqa import NISQA
from .paraformer import Paraformer
from .parakeet_nemo import Parakeet
from .qwen3_asr import Qwen3ASR
from .wavlm import WavLM
from .wavlm_windowed import WindowedWavLM
from .whisper_transformers import Whisper

_ENGINES = {
    "whisper_transformers": Whisper(),
    "paraformer": Paraformer(),
    "qwen3_asr": Qwen3ASR(),
    "parakeet_nemo": Parakeet(),
    "wavlm": WavLM(),
    "wavlm_windowed": WindowedWavLM(),
    "nisqa_tts": NISQA(),
}


def engine_for(name):
    try:
        return _ENGINES[name]
    except KeyError:
        raise ValueError("Unsupported evaluator engine: " + str(name)) from None
