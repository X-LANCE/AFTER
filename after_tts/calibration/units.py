"""Text-only output units, independent of acoustic labels and TTS tokenization."""

import unicodedata

from hanziconv import HanziConv

from .mapping import clean


def is_cjk(c):
    n = ord(c)
    return any(
        a <= n <= b
        for a, b in [
            (0x3400, 0x4DBF),
            (0x4E00, 0x9FFF),
            (0xF900, 0xFAFF),
            (0x20000, 0x2FA1F),
            (0x30000, 0x323AF),
        ]
    )


def kept(c):
    return c == "'" or unicodedata.category(c)[0] in "LN"


def output_units(text, language):
    if language not in ("zh", "en"):
        raise ValueError("unsupported language")
    text = HanziConv.toSimplified(unicodedata.normalize("NFKC", text)).replace("’", "'")
    out = []
    separated = "".join(c if kept(c) else " " for c in text)
    for segment in separated.split():
        buf = []
        for c in segment:
            if is_cjk(c):
                if buf:
                    out.append("".join(buf))
                    buf = []
                out.append(c)
            else:
                buf.append(c)
        if buf:
            out.append("".join(buf))
    # Quote-only segments are punctuation, not spoken output units.
    out = [v.strip("'") for v in out if clean(v)]
    if not out or any(not clean(v) for v in out):
        raise ValueError("empty text output unit")
    if "".join(clean(v) for v in out) != clean(text):
        raise ValueError("unit normalization changed transcript content")
    return out
