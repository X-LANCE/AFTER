"""Map normalized units to visible text tokens, including byte fallbacks."""

import re
import unicodedata
from functools import lru_cache

import torch
from hanziconv import HanziConv


@lru_cache(maxsize=4096)
def clean(text):
    normalized = HanziConv.toSimplified(unicodedata.normalize("NFKC", text)).casefold()
    return "".join(c for c in normalized if c.isalnum())


def unit_character_spans(source, labels):
    """Resolve exact ordered labels in canonical text, requiring unique owners.

    A scored population may omit an unannotated source word. Skipped characters
    remain in model coordinates. Earliest and latest feasible placements must
    agree; ambiguous repeated labels never receive guessed positions.
    """
    if not labels or any(not label for label in labels):
        raise ValueError("unit labels must be nonempty")
    (earliest, cursor) = ([], 0)
    for label in labels:
        start = source.find(label, cursor)
        if start < 0:
            raise ValueError("unit text has no ordered exact source match")
        earliest.append((start, start + len(label)))
        cursor = start + len(label)
    (latest, cursor) = ([], len(source))
    for label in reversed(labels):
        start = source.rfind(label, 0, cursor)
        if start < 0:
            raise ValueError("unit text has no ordered exact source match")
        latest.append((start, start + len(label)))
        cursor = start
    if earliest != list(reversed(latest)):
        raise ValueError("unit text has ambiguous source owners")
    return earliest


def byte_decoder():
    ordinary = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    missing = [v for v in range(256) if v not in ordinary]
    return {
        chr(c): v
        for (c, v) in zip(ordinary + list(range(256, 256 + len(missing))), ordinary + missing)
    }


def ownership(text, tokens, units, config):
    sentencepiece = config["family"] == "voxcpm2"
    alphabet = None if sentencepiece else byte_decoder()
    (raw, owners) = (bytearray(), [])
    for index, token in enumerate(tokens):
        if sentencepiece:
            if token in {"<audio_start>", "<audio_end>", "<s>", "</s>"}:
                continue
            match = re.fullmatch(r"<0x([0-9A-Fa-f]{2})>", token)
            part = bytes([int(match[1], 16)]) if match else token.replace("▁", " ").encode()
        else:
            if token == "<tts_eos>":
                continue
            part = bytes(alphabet[c] for c in token)
        raw.extend(part)
        owners.extend([index] * len(part))
    decoded = bytes(raw).decode("utf-8", errors="strict")
    if clean(decoded) != clean(text):
        raise ValueError("Decoded tokens differ from source text")
    return token_ownership(decoded, owners, len(tokens), units, config)


def token_ownership(decoded, owners, width, units, config):
    shift = -1 if config["family"] == "qwen3_tts" else 0
    owner = torch.zeros(len(units), width)
    (normalized, token_ranges) = ([], [])
    offset = 0
    for char in decoded:
        end = offset + len(char.encode("utf-8"))
        for value in clean(char):
            normalized.append(value)
            token_ranges.append((owners[offset], owners[end - 1] + 1))
        offset = end
    source = "".join(normalized)
    spans = unit_character_spans(source, [clean(label) for label in units])
    for i, (start, end) in enumerate(spans):
        left = max(0, token_ranges[start][0] - shift)
        right = min(width, token_ranges[end - 1][1] - shift)
        if left >= right:
            raise ValueError("Unit without a token")
        owner[i, left:right] = 1
    return owner / owner.sum(0).clamp_min(1)
