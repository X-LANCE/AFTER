"""Run from the repository root after obtaining the relevant upstream SDK."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import soundfile as sf
import torch

from .api import TTS, Calibration, VoicePrompt


def rows(path):
    for line in path.read_text().splitlines():
        if line.strip():
            item = json.loads(line)
            for k in ("audio", "prompt_audio"):
                if k in item:
                    item[k] = str((path.parent / item[k]).resolve(strict=True))
            yield item


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=["check", "speak", "extract", "fit", "features", "align", "train"]
    )
    parser.add_argument("--bundle", type=Path, default=Path("weights"))
    parser.add_argument("--model", required=True, help="Model ID from the supported models table")
    parser.add_argument("--base", type=Path)
    parser.add_argument("--wetext")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device")
    parser.add_argument("--input-mode", choices=["fulltext", "streaming"], default="fulltext")
    parser.add_argument("--evaluation", choices=["hard", "long"])
    parser.add_argument("--aci2", action="store_true")
    parser.add_argument("--strength", type=float)
    parser.add_argument("--tau", type=float)
    parser.add_argument("--calibration", choices=["online", "offline", "absolute"])
    parser.add_argument("--lookahead", type=int, choices=[0, 1, 2])
    parser.add_argument("--hmm", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--uncalibrated", action="store_true")
    parser.add_argument("--efficient", action="store_true")
    parser.add_argument("--seed", type=int, help="Override synthesis seed for every request")
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--capture", type=Path, help="Generated speech feature archive")
    parser.add_argument(
        "--save-features", action="store_true", help="Save generated features with speak"
    )
    args = parser.parse_args()
    if args.save_features and (args.action != "speak" or args.aci2 or args.efficient):
        parser.error("--save-features requires speak without --aci2 or --efficient")
    if args.capture and args.action != "features":
        parser.error("--capture requires features")
    if args.validation and args.action != "train":
        parser.error("--validation requires train")
    if args.device is None:
        args.device = "cpu" if args.capture or args.action in ("check", "train") else "cuda:0"
    if args.lookahead is not None and args.calibration != "online":
        parser.error("--lookahead requires --calibration online")
    if (args.strength is not None or args.tau is not None) and not args.aci2:
        parser.error("--strength and --tau require --aci2")
    if args.action == "align" and args.calibration is None:
        args.calibration = "offline"
    if args.calibration and args.action not in ("features", "train", "align"):
        parser.error("Calibration requires recordings. Use align with text and audio.")
    if args.action in ("train", "features") and not args.calibration:
        parser.error("Select a calibration readout")
    if args.action != "speak" and (args.aci2 or args.efficient or args.evaluation):
        parser.error("Generation options require speak")
    readout = args.calibration
    if args.calibration:
        mapping = {"mode": args.calibration}
        if args.lookahead is not None:
            mapping["lookahead"] = args.lookahead
        readout = Calibration.from_mapping(mapping).variant
    m = TTS.from_pretrained(
        args.model,
        base=args.base,
        bundle=args.bundle,
        device="cpu" if args.action in ("check", "train") else args.device,
        repo_root=".",
        wetext=args.wetext,
        input_mode=args.input_mode,
    )
    if args.action in ("extract", "fit"):
        recipe = m.config("training", m.record["family"])
    if args.action == "check":
        m.hmm.indices(m.record["aci2"]["heads"])
        for name in m.record["calibration"]:
            m.checkpoint(name)
        print(args.model, args.input_mode, sorted(m.record["calibration"]))
        return
    if not args.input or not args.out:
        parser.error("Supply --input and --out")
    if args.hmm:
        if not args.aci2:
            parser.error("--hmm requires speak --aci2")
        from .attention_modeling import GMMHMM

        payload = json.loads(args.hmm.read_text())
        if payload.pop("profile") != m.profile or payload["layout"] != m.hmm.layout:
            raise ValueError("Wrong HMM profile")
        m.hmm = GMMHMM(payload, device=m.device)
    if args.uncalibrated and (args.action != "align" or readout != "online-0"):
        parser.error("Viterbi baseline requires align --calibration online --lookahead 0")
    if args.checkpoint:
        if not readout:
            parser.error("Select the calibration readout for this checkpoint")
        m.replace_checkpoint(readout, args.checkpoint)
    if args.action in ("fit", "train"):
        samples = torch.load(args.input, map_location="cpu", weights_only=True)
        if args.action == "train":
            from .calibration.training import train

            budget = m.config("training", "calibration")
            if args.epochs is not None:
                budget["epochs"] = args.epochs
            validation = (
                torch.load(args.validation, map_location="cpu", weights_only=True)
                if args.validation
                else ()
            )
            train(
                m.checkpoint(readout),
                samples,
                args.out,
                validation=validation,
                device=args.device,
                **budget,
            )
        else:
            from .attention_modeling.fitting import (
                AttentionSample,
                FitConfig,
                fit_model,
            )

            if samples["model"] != m.profile:
                raise ValueError("Extraction and fit profiles differ")
            if args.iterations is not None:
                recipe["outer_iterations"] = args.iterations
            recipe = FitConfig(text_layout=m.record["input_mode"], **recipe)
            fit, _ = fit_model(
                [AttentionSample(**s) for s in samples["items"]], recipe, device=args.device
            )
            fit.reference_length = m.hmm.parameters["reference_length"]
            out = {
                "profile": m.profile,
                "parameters": fit.export(),
                "layout": m.hmm.layout,
                "sigma_floor": recipe.sigma_floor,
                "inference_transition": json.loads((m.root / m.profile / "hmm.json").read_text())[
                    "inference_transition"
                ],
            }
            args.out.write_text(json.dumps(out, allow_nan=False))
        return
    if args.action == "speak":
        args.out.mkdir(parents=True, exist_ok=True)
        samples = []
        for i, item in enumerate(rows(args.input)):
            if args.seed is not None:
                item["seed"] = args.seed
            result = m.generate(
                item["text"],
                prompt=VoicePrompt(item["prompt_audio"], item["prompt_text"]),
                language=item["language"],
                seed=item.get("seed", 42),
                aci2=args.aci2,
                capture_features=args.save_features,
                efficient=args.efficient,
                strength=args.strength,
                tau=args.tau,
                evaluation=args.evaluation,
            )
            result.save(args.out / f"{i:06}.wav")
            if args.save_features:
                samples.append((str(item.get("id", f"{i:06}")), result.features))
        if samples:
            from .runtime.capture import save_batch

            save_batch(args.out / "features.npz", samples)
        return
    data = []
    if args.action == "features":
        from .calibration.features import captured, features

        cp = m.checkpoint(readout)
        if args.capture:
            torch.save(
                [dict(x, spans=row["spans"]) for row, x in captured(cp, args.input, args.capture)],
                args.out,
            )
            return
    for item in rows(args.input):
        if args.action == "align":
            prediction = m._align(
                item["text"],
                item["audio"],
                item["language"],
                readout,
                uncalibrated=args.uncalibrated,
            )
            data.append({"id": item["id"], **prediction})
            continue
        waveform, rate = sf.read(item["audio"], dtype="float32")
        if waveform.ndim != 1:
            raise ValueError("Supply mono recordings")
        inputs = (waveform, rate, item["text"], item["language"])
        if args.action == "extract":
            from .attention_modeling.fitting import AttentionSample

            if len(waveform) / rate < (recipe.get("min_duration") or 0):
                raise ValueError("Recording shorter than fit recipe minimum duration")
            a = m.extractor(*inputs)
            sample = AttentionSample(
                item["id"],
                a.attention,
                a.visible_text_lengths,
                m.record["input_mode"],
            )
            sample.validate()
            data.append(asdict(sample))
        else:
            x = features(m.extractor, cp, *inputs)
            x["spans"] = item["spans"]
            data.append(x)
    if not data:
        raise ValueError("Empty manifest")
    if args.action == "align":
        args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in data))
    else:
        torch.save(
            {"model": m.profile, "items": data} if args.action == "extract" else data, args.out
        )


if __name__ == "__main__":
    main()
