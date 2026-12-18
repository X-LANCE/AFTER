"""Teacher-forced acoustic evidence, Viterbi readouts and position L1 training."""

import codecs
import json
import math
from pathlib import Path

import torch

from ..attention_modeling.prefix import frame_states
from .coordinates import states_to_anchors
from .mapping import byte_decoder, clean, ownership, token_ownership
from .units import output_units


def publish_frames(n, lookahead):
    return (torch.arange(n) + lookahead).clamp_max(n - 1)


def uses_prefix(profile):
    return profile["family"] == "qwen3_tts" and profile["input_mode"] == "streaming"


def prefix_coordinates(tokens, visible, language, profile, *, absolute=False):
    """Coordinates and output bounds at each newly visible text key."""
    if not uses_prefix(profile):
        return None, None
    if visible[-1] < len(tokens) - 1:
        raise ValueError("Speech ended before the target text was visible")
    decode = codecs.getincrementaldecoder("utf-8")()
    alphabet = byte_decoder()
    text, owners = "", []
    # Index by visible key count. The first prediction may see only the prompt.
    bounds, coordinates = [0], [torch.tensor([1.5])]
    for i, token in enumerate(tokens):
        ended = token == "<tts_eos>"
        data = b"" if ended else bytes(alphabet[c] for c in token)
        owners.extend([i] * len(data))
        text += decode.decode(data, final=ended)
        units = output_units(text, language) if clean(text) else []
        # A following letter can extend an unfinished word, even across byte tokens.
        partial = bool(units) and not ended and output_units(text + "x", language) != units + ["x"]
        bounds.append(2 * len(units) + int(ended) - int(partial))
        if absolute:
            continue
        if units:
            owner = token_ownership(text, owners, i + 2, units, profile)
            coordinates.append(states_to_anchors(torch.arange(i + 1), owner))
        else:
            coordinates.append(torch.full((i + 1,), 1.5))
    limits = torch.tensor(bounds, dtype=torch.float32)[visible]
    if absolute:
        return limits, None
    return limits, torch.nn.utils.rnn.pad_sequence(coordinates, batch_first=True)


@torch.inference_mode()
def features(extract, cp, waveform, rate, text, language):
    """Gather pre-output-projection contexts on exactly the HMM prediction rows."""
    c = cp.config
    heads = c["heads"]
    result = extract(waveform, rate, text, language, selected_heads=tuple(heads))
    attention, contexts = result.attention, result.contexts
    n = attention.shape[1]
    if n < 1 or contexts.shape[0] != n:
        raise ValueError("Mismatched prediction and context rows")
    duration = len(waveform) / rate
    step = cp.profile["frame_seconds"]
    n = min(n, math.ceil((duration - 1e-9) / step))
    ends = torch.arange(1, n + 1, dtype=torch.float64) * step
    ends[-1] = duration
    visible = result.visible_text_lengths[:n]
    bounds = coords = None
    if not cp.net.bidirectional:
        bounds, coords = prefix_coordinates(
            result.tokens, visible, language, cp.profile, absolute=cp.net.absolute
        )
    x = _sample(cp, text, language, contexts[:n], ends, "real", bounds)
    if not cp.net.absolute:
        emissions = cp.feature_model.emissions(
            attention[:, :n],
            objective="reverse_kl",
            visible_key_lengths=visible,
        )
        causal, delayed = frame_states(
            emissions,
            cp.feature_transitions,
            lookahead=cp.net.lookahead,
            offline=cp.net.bidirectional,
        )
        if coords is not None:
            publish = publish_frames(n, cp.net.lookahead)
            x["anchor"] = coords[visible[:, None], causal]
            x["residual"] = coords[visible[publish, None], delayed]
            return x
        owner = ownership(text, result.tokens, x["units"], cp.profile)
        x.update(
            anchor=states_to_anchors(causal, owner), residual=states_to_anchors(delayed, owner)
        )
    return x


def _sample(cp, text, language, context, ends, domain, bounds):
    x = {
        "context": context,
        "ends": ends,
        "units": output_units(text, language),
        "domain": domain,
        "heads": cp.config["heads"],
        "model": cp.config["tts_model_id"],
        "variant": cp.config["variant"],
    }
    if bounds is not None and not cp.net.bidirectional:
        x["limit"] = bounds[publish_frames(len(ends), cp.net.lookahead)]
    return x


def captured(cp, manifest, archive):
    """Read the original generation contexts and Viterbi tracks in manifest order."""
    import numpy as np

    rows = [json.loads(line) for line in Path(manifest).read_text().splitlines()]
    with np.load(archive, allow_pickle=False) as data:
        if (
            data["profile"].item() != cp.profile["name"]
            or data["heads"].tolist() != cp.config["heads"]
        ):
            raise ValueError("Wrong feature model or head order")
        if data["ids"].tolist() != [r["id"] for r in rows]:
            raise ValueError("Feature and manifest IDs differ")
        offsets = data["offsets"]
        bounds = None
        if uses_prefix(cp.profile) and not cp.net.bidirectional:
            if "bounds" not in data:
                raise ValueError("Missing per-frame text bounds for online calibration")
            bounds = torch.from_numpy(data["bounds"])
        contexts, ends = (torch.from_numpy(data[k]) for k in ("context", "ends"))
        if not cp.net.absolute:
            anchors = torch.from_numpy(data["anchors"])
    for row, start, stop in zip(rows, offsets[:-1], offsets[1:], strict=True):
        x = _sample(
            cp,
            row["text"],
            row["language"],
            contexts[start:stop],
            ends[start:stop],
            "free",
            None if bounds is None else bounds[start:stop],
        )
        if not cp.net.absolute:
            a = anchors[start:stop]
            x.update(
                anchor=a[:, 3 if cp.net.bidirectional else 0],
                residual=a[:, 3 if cp.net.bidirectional else cp.net.lookahead],
            )
        yield row, x
