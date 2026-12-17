"""Request-local decoding features for calibration replay."""

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ..attention_modeling.prefix import delayed_states, traceback
from ..calibration.coordinates import states_to_anchors
from ..calibration.features import prefix_coordinates, publish_frames
from ..calibration.mapping import ownership
from ..calibration.units import output_units
from ..config import calibration_heads


@dataclass(frozen=True)
class Features:
    profile: str
    heads: list[int]
    text: str
    language: str
    context: torch.Tensor
    anchors: torch.Tensor
    ends: torch.Tensor
    bounds: torch.Tensor | None = None

    def save(self, path):
        """Write the feature archive and its matching text manifest."""
        save_batch(path, [(Path(path).stem, self)])


def save_batch(path, samples):
    path = Path(path)
    if path.suffix != ".npz":
        raise ValueError("Use a .npz filename for generated features")
    ids, features = zip(*samples)
    if len(set(ids)) != len(ids):
        raise ValueError("Feature IDs must be unique")
    manifest = "".join(
        json.dumps({"id": i, "text": x.text, "language": x.language}, ensure_ascii=False) + "\n"
        for i, x in samples
    )
    arrays = {
        "profile": features[0].profile,
        "heads": features[0].heads,
        "ids": ids,
        "offsets": np.cumsum([0] + [len(x.ends) for x in features]),
        "context": torch.cat([x.context for x in features]).numpy(),
        "anchors": torch.cat([x.anchors for x in features]).numpy(),
        "ends": torch.cat([x.ends for x in features]).numpy(),
    }
    if features[0].bounds is not None:
        arrays["bounds"] = torch.cat([x.bounds for x in features]).numpy()
    np.savez_compressed(path, **arrays)
    path.with_suffix(".jsonl").write_text(manifest, encoding="utf-8")


class Capture:
    def __init__(self, profile, heads, language):
        self.profile, self.heads, self.language = profile, heads, language
        self.history = defaultdict(list)
        self.frames = []

    def begin(self, text, tokens, prompt_keys):
        self.text, self.tokens, self.prompt_keys = text, tokens, prompt_keys

    def record(self, layer, endpoint, pointer, output):
        self.history[layer].append((endpoint, pointer, output))

    def commit(self):
        """Accept the latest prediction as a speech frame."""
        self.frames.append(len(next(iter(self.history.values()))) - 1)

    def _layer(self, layer):
        history = self.history[layer]
        steps = self.frames
        pointers = [p.cpu() for _, p, _ in history]
        endpoints = torch.stack([history[i][0] for i in steps]).cpu()
        values = [history[i][2] for i in steps]
        visible = torch.tensor([pointers[i].shape[1] for i in steps]) - self.prompt_keys
        paths = [endpoints]
        paths.extend(delayed_states(endpoints, pointers, steps, lag) for lag in (1, 2))
        # Walk the final path once. FILL can advance the tracker between accepted frames.
        offline = endpoints.clone()
        for t in range(len(steps) - 2, -1, -1):
            offline[t] = traceback(offline[t + 1], pointers[steps[t] + 1 : steps[t + 1] + 1])
        paths.append(offline)
        states = (torch.stack(paths, 1) - self.prompt_keys).clamp_min(0)
        return torch.stack(values).float().cpu(), states, visible

    def finish(self, duration):
        if not self.frames:
            raise ValueError("No speech frames to capture")
        layers = [layer - 1 for layer, _ in calibration_heads(self.profile)]
        order = sorted(range(len(layers)), key=layers.__getitem__)
        restore = [order.index(i) for i in range(len(order))]
        parts = [self._layer(layer) for layer in sorted(set(layers))]
        context = torch.cat([x for x, _, _ in parts], 1)[:, restore]
        states = torch.cat([x for _, x, _ in parts], 2)[:, :, restore]
        units = output_units(self.text, self.language)
        owner = ownership(self.text, self.tokens, units, self.profile)
        anchors = states_to_anchors(states, owner)
        n = len(self.frames)
        visible = parts[0][2]
        bounds, coords = prefix_coordinates(self.tokens, visible, self.language, self.profile)
        if coords is not None:
            for lag in range(3):
                publish = publish_frames(n, lag)
                anchors[:, lag] = coords[visible[publish, None] - 1, states[:, lag]]
        ends = torch.arange(1, n + 1, dtype=torch.float64) * self.profile["frame_seconds"]
        ends[-1] = duration
        if n > 1 and ends[-2] >= duration:
            raise ValueError("Frame count exceeds the generated waveform")
        return Features(
            self.profile["name"],
            self.heads,
            self.text,
            self.language,
            context,
            anchors,
            ends,
            bounds,
        )
