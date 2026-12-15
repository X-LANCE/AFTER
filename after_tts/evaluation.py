"""Local evaluation on a declared sample population."""

import hashlib
import json
from pathlib import Path

from .calibration.mapping import clean, unit_character_spans


def materialize(manifest, seed_root, output, *, prompts=None):
    """Resolve allowed local audio. Prompt transcripts come from the user's Seed metadata."""
    root = Path(seed_root).resolve()
    records = []
    for line in Path(manifest).read_text().splitlines():
        r = json.loads(line)
        field = "prompt_audio" if "prompt_audio" in r else "audio"
        wav = (root / r[field]).resolve(strict=True)
        if not wav.is_relative_to(root):
            raise ValueError("Audio path escapes the local corpus")
        if "sha256" in r and hashlib.sha256(wav.read_bytes()).hexdigest() != r["sha256"]:
            raise ValueError("Unexpected evaluation recording")
        if field == "prompt_audio":
            if hashlib.sha256(wav.read_bytes()).hexdigest() != r["prompt_sha256"]:
                raise ValueError("Unexpected Seed prompt recording")
            r["prompt_text"] = prompts[wav.stem]
        r[field] = str(wav)
        records.append(r)
    Path(output).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))


def replay_free(model, manifest, features, calibration):
    """Replay captured generation frames. Re-encoding a WAV changes the model inputs."""
    from .calibration.features import captured
    from .calibration.readout import timestamps

    cp = model.checkpoint("online-0" if calibration is None else calibration.variant)
    for row, x in captured(cp, manifest, features):
        yield (
            row,
            {
                "id": row["id"],
                "units": x["units"],
                "boundaries": timestamps(cp, x, uncalibrated=calibration is None),
            },
        )


def alignment_scores(item, prediction):
    """Return one boundary error in seconds per MFA interval, or None if unmatched."""
    if item["id"] != prediction["id"]:
        raise ValueError("Mismatched sample")
    source = clean(item["text"])
    units = unit_character_spans(source, [clean(t) for t in prediction["units"]])
    refs = unit_character_spans(source, [clean(t) for _, _, t in item["units"]])
    # One MFA interval can span multiple predicted characters.
    starts, ends = {}, {}
    for (i, j), (a, b) in zip(units, prediction["boundaries"], strict=True):
        starts[i], ends[j] = a[0], b[0]
    return [
        (abs(starts[i] - a) + abs(ends[j] - b)) / 2 if i in starts and j in ends else None
        for (i, j), (a, b, _) in zip(refs, item["units"])
    ]


def summarize(errors):
    """Average over MFA intervals in one language, independent of utterance length."""
    total = count = 0
    seconds = 0.0
    for error in errors:
        total += 1
        if error is not None:
            seconds += error
            count += 1
    return {
        "boundary_mae_ms": 1000 * seconds / count if count else None,
        "coverage": count / total if total else 0,
        "valid_units": count,
        "total_units": total,
    }


def best_error(protocol, ids, records):
    """Choose a whole transcript per trial, then divide corpus totals."""
    ids = list(ids)
    if (
        len(ids) != len(set(ids))
        or len(ids) != protocol["samples"]
        or set(ids) != set(protocol.get("ids", ids))
    ):
        raise ValueError("Invalid sample population")
    expected = {(key, seed) for key in ids for seed in protocol["seeds"]}
    errors = units = 0
    for key, seed, results in records:
        if (key, seed) not in expected or set(results) != set(protocol["best"]):
            raise ValueError("Unexpected trial or recognizer population")
        expected.remove((key, seed))
        alternatives = [results[name] for name in protocol["best"]]
        if len({(r["ref_norm"], r["reference_units"]) for r in alternatives}) != 1:
            raise ValueError("Different normalized references")
        best = min(alternatives, key=lambda r: r["errors"])
        if best["reference_units"] <= 0 or best["errors"] < 0:
            raise ValueError("Invalid edit counts")
        errors += best["errors"]
        units += best["reference_units"]
    if expected:
        raise ValueError("Missing trials")
    return 100 * errors / units


def evaluator(spec, weights, device):
    from .tts_evaluation.engines import engine_for

    engine = engine_for(spec["engine"])
    engine.validate(spec["semantics"])
    return engine.load(weights, spec["semantics"], device)


def seed_prompts(metadata):
    """Read prompt text and path from the official English meta.lst."""
    result = {}
    for line in Path(metadata).read_text(encoding="utf-8").splitlines():
        if line.strip():
            _, text, wav, *_ = line.split("|")
            key = Path(wav.strip()).stem
            if not text.strip() or result.setdefault(key, text.strip()) != text.strip():
                raise ValueError("Missing or inconsistent transcript for " + key)
    return result
