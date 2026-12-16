"""Seed-TTS ASR and normalization maintained by AFTER.

Adapted from FAIRTTS/scripts/compute_seedtts_wer_official.py.
Copyright 2026 Alibaba Cloud. Licensed under Apache-2.0;
see licenses/FAIRTTS-Apache-2.0.txt. The optional punctuation fallback
was removed: zhon 2.1.1 defines the required punctuation inventory.
"""

import string

from zhon.hanzi import punctuation as zh_punctuation

PUNCTUATION_ALL = zh_punctuation + string.punctuation

WHITESPACE_NORMALIZATION = "seedtts-whitespace-v2"
NORMALIZATIONS = {"seedtts-official-v1", WHITESPACE_NORMALIZATION}


def normalize_pair(
    hypo: str, truth: str, lang: str, *, normalization: str = WHITESPACE_NORMALIZATION
) -> tuple[str, str]:
    if normalization not in NORMALIZATIONS:
        raise ValueError("Unknown ASR normalization: " + normalization)
    if normalization == WHITESPACE_NORMALIZATION:
        # Canonicalize before punctuation removal: zhon includes ideographic space.
        # jiwer splits words on ASCII spaces, so raw line breaks are not sufficient.
        hypo, truth = " ".join(hypo.split()), " ".join(truth.split())
    for x in PUNCTUATION_ALL:
        if x == "'":
            continue
        truth = truth.replace(x, "")
        hypo = hypo.replace(x, "")
    if lang == "zh":
        truth = " ".join([x for x in truth])
        hypo = " ".join([x for x in hypo])
    elif lang == "en":
        truth = truth.lower()
        hypo = hypo.lower()
        if normalization == WHITESPACE_NORMALIZATION:
            hypo, truth = " ".join(hypo.split()), " ".join(truth.split())
    else:
        raise NotImplementedError(lang)
    return hypo, truth
