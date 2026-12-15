"""Teacher-forced acoustic evidence, Viterbi readouts and position L1 training."""

import json
import math
from pathlib import Path

import torch

from ..attention_modeling.prefix import frame_states
from .coordinates import states_to_anchors
from .mapping import ownership
from .units import output_units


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
    x = _sample(cp, text, language, contexts[:n], ends, "real")
    if not cp.net.absolute:
        emissions = cp.feature_model.emissions(
            attention[:, :n],
            objective="reverse_kl",
            visible_key_lengths=result.visible_text_lengths[:n],
        )
        causal, delayed = frame_states(
            emissions,
            cp.feature_transitions,
            lookahead=cp.net.lookahead,
            offline=cp.net.bidirectional,
        )
        owner = ownership(text, result.tokens, x["units"], cp.profile)
        x.update(
            anchor=states_to_anchors(causal, owner), residual=states_to_anchors(delayed, owner)
        )
    return x


def _sample(cp, text, language, context, ends, domain):
    return {
        "context": context,
        "ends": ends,
        "units": output_units(text, language),
        "domain": domain,
        "heads": cp.config["heads"],
        "model": cp.config["tts_model_id"],
        "variant": cp.config["variant"],
    }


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
        contexts, ends = (torch.from_numpy(data[k]) for k in ("context", "ends"))
        if not cp.net.absolute:
            anchors = torch.from_numpy(data["anchors"])
    for row, start, stop in zip(rows, offsets[:-1], offsets[1:], strict=True):
        x = _sample(
            cp, row["text"], row["language"], contexts[start:stop], ends[start:stop], "free"
        )
        if not cp.net.absolute:
            a = anchors[start:stop]
            x.update(
                anchor=a[:, 3 if cp.net.bidirectional else 0],
                residual=a[:, 3 if cp.net.bidirectional else cp.net.lookahead],
            )
        yield row, x
