import json
import os
from pathlib import Path

import pytest
import torch
import yaml

from after_tts import TTS, Calibration, VoicePrompt
from after_tts.aci2 import Controller
from after_tts.calibration.readout import predict, timestamps
from after_tts.calibration.training import train
from after_tts.config import calibration_heads
from after_tts.evaluation import best_error
from after_tts.tts_evaluation.engines import engine_for

ROOT = Path(os.environ.get("AFTER_WEIGHTS", "weights"))


QWEN = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
READOUTS = ("online-0", "online-1", "online-2", "offline", "absolute")


def model_for(model_id=QWEN, **kwargs):
    return TTS.from_pretrained(model_id, bundle=ROOT, device="cpu", **kwargs)


def test_matrix():
    modes = list((Path(__file__).resolve().parents[1] / "configs/models").glob("*.yaml"))
    assert len(modes) == 11
    profiles = model_for().config("evaluation", "alignment")["profiles"]
    assert set(profiles) == {file.stem for file in modes}
    for file in modes:
        spec = yaml.safe_load(file.read_text())
        model = model_for(spec["model_id"], input_mode=spec["input_mode"])
        if spec["family"] == "cosyvoice3":
            expected = "llm.rl.pt" if spec["model_id"].endswith("_RL") else "llm.pt"
            assert model.record["model_weight"] == expected
        assert model.profile == file.stem
        cfg = model.record["aci2"]
        Controller(model.hmm, **cfg)
        if spec["family"] == "qwen3_tts" and spec["input_mode"] == "streaming":
            full = model_for(spec["model_id"])
            assert calibration_heads(spec) == calibration_heads(full.record)
        if model.profile == "cosy-fulltext":
            assert len(cfg["heads"]) == 9 and cfg["heads"][-1] == [17, 4]
        if spec["family"] == "dots_tts":
            assert len(cfg["heads"]) == 16 and cfg["strength"] == 0.99
        assert set(spec["calibration"]) == set(READOUTS)
        for variant in model.record["calibration"]:
            cp = model.checkpoint(variant)
            assert torch.equal(cp.feature_transitions, model.hmm.transitions[cp.config["heads"]])
            assert set(cp.payload) == {"config", "stats", "model"}
            c = cp.config
            nh = cp.shared_fit.layout["heads_per_layer"]
            assert [[h // nh + 1, h % nh + 1] for h in c["heads"]] == cp.heads
            assert cp.net.rnn.hidden_size == (137 if variant == "offline" else 232)
            stats = cp.payload["stats"]
            ctx = torch.randn(8, *stats["context_mean"].shape)
            x = {
                "context": ctx,
                "anchor": torch.ones(8, 4),
                "residual": torch.ones(8, 4),
                "ends": torch.arange(1, 9) * spec["frame_seconds"],
                "units": ["a", "b"],
                "model": model.profile,
                "heads": c["heads"],
                "variant": c["variant"],
            }
            y = predict(cp.net, stats, x)
            assert y.shape == (8,) and torch.isfinite(y).all() and (y[1:] >= y[:-1]).all()
            assert len(timestamps(cp, x)) == 2
            assert sum(p.numel() for p in cp.net.parameters()) < 1_000_000
            if variant == "absolute":
                assert set(stats) == {"context_mean", "context_std"}
                del x["anchor"], x["residual"]
                torch.testing.assert_close(predict(cp.net, stats, x), y)


@pytest.mark.parametrize("variant", READOUTS)
def test_train(tmp_path, variant):
    model = model_for()
    cp = model.checkpoint(variant)
    x = {
        "context": torch.randn(8, 4, 128),
        "anchor": torch.rand(8, 4),
        "residual": torch.rand(8, 4),
        "ends": torch.arange(1, 9) * 0.08,
        "units": ["a", "b"],
        "heads": cp.config["heads"],
        "variant": cp.config["variant"],
        "model": model.profile,
        "spans": [[0, 0.2], [0.3, 0.5]],
    }
    file = tmp_path / "test.pt"
    short = {k: v[:-1] if isinstance(v, torch.Tensor) else v for k, v in x.items()}
    batch = [dict(x, domain="real"), dict(short, domain="free")]
    recipe = model.config("training", "calibration")
    train(cp, batch, file, validation=batch, **dict(recipe, epochs=1))
    model.replace_checkpoint(variant, file)
    assert len(timestamps(model.checkpoint(variant), x)) == 2


def test_protocols():
    for name in ("hard-en", "hard-zh", "long-en", "long-zh"):
        protocol = model_for().config("evaluation", name)
        for spec in protocol["engines"].values():
            engine_for(spec["engine"]).validate(spec["semantics"])
    spec = {"samples": 1, "seeds": [1, 2], "best": ["a", "b"]}

    def trial(seed, a, b):
        return (
            "item",
            seed,
            {
                k: {"errors": e, "ref_norm": "a b", "reference_units": 2}
                for k, e in zip("ab", [a, b])
            },
        )

    assert best_error(spec, ["item"], [trial(1, 0, 1), trial(2, 2, 1)]) == 25
    with pytest.raises(ValueError):
        best_error(spec, ["item"], [trial(1, 0, 1)])


def test_hmm_fit():
    from after_tts.attention_modeling.fitting import (
        AttentionSample,
        FitConfig,
        evaluate,
        fit_model,
    )

    sample = AttentionSample(
        "short",
        torch.tensor([[[0.8, 0.2], [0.6, 0.4], [0.2, 0.8]]]),
    )
    fit, history = fit_model([sample], FitConfig(outer_iterations=1))
    assert history and len(fit.export()["alpha"]) == 1
    assert 0 <= evaluate(fit, [sample])["viterbi_hellinger_per_row"][0] <= 1


def test_guards(tmp_path):
    from after_tts.calibration.training import target

    with pytest.raises(ValueError):
        target(torch.tensor([1.0]), [[0.2, 0.1]])
    m = model_for()
    for options in (
        {"calibration": Calibration.offline()},
        {"calibration": Calibration.online(), "aci2": True},
        {"strength": 0.1},
        {"on_alignment": print},
        {"calibration": "online-l1"},
        {"efficient": True},
    ):
        with pytest.raises((TypeError, ValueError)):
            m.generate("hello", prompt=VoicePrompt("missing.wav", "hello"), **options)
    with pytest.raises(ValueError):
        model_for("openbmb/VoxCPM2", input_mode="streaming")
    with pytest.raises(ValueError):
        model_for("qwen-fulltext")
    for value in (True, 3, -1, 1.0, None):
        with pytest.raises(ValueError):
            Calibration.online(value)
    assert Calibration.from_mapping({"mode": "online", "lookahead": 1}) == Calibration.online(1)
    for value in ({"mode": "offline", "lookahead": 0}, "online-l1", {"mode": "online-l1"}):
        with pytest.raises((TypeError, ValueError)):
            Calibration.from_mapping(value)
    with pytest.raises(TypeError):
        Calibration.offline(lookahead=0)
    with pytest.raises(ValueError):
        Controller(m.hmm, heads=[[1, 1]], strength=-1)


def test_boundaries():
    from after_tts.evaluation import alignment_scores, summarize

    item = {"id": "u", "text": "Hello, 世界", "units": [[0, 0.2, "Hello"], [0.2, 0.6, "世界"]]}
    prediction = {
        "id": "u",
        "units": ["Hello", "世", "界"],
        "boundaries": [[[0, 0], [0.2, 0.3]], [[0.2, 0.3], [0.4, 0.5]], [[0.4, 0.5], [0.6, 0.6]]],
    }
    result = summarize(alignment_scores(item, prediction))
    assert result["boundary_mae_ms"] == 0 and result["coverage"] == 1
    prediction["boundaries"][-1][1][0] = 0.7
    assert summarize(alignment_scores(item, prediction))["boundary_mae_ms"] == pytest.approx(25)


def test_reconstruction(tmp_path):
    import hashlib

    from after_tts.evaluation import materialize, seed_prompts

    meta = tmp_path / "meta.lst"
    meta.write_text("item|test transcript|wavs/test.wav|target|groundtruth.wav\n")
    audio = tmp_path / "test.wav"
    audio.write_bytes(b"test")
    source = tmp_path / "manifest.jsonl"
    source.write_text(
        json.dumps(
            {"prompt_audio": "test.wav", "prompt_sha256": hashlib.sha256(b"test").hexdigest()}
        )
    )
    out = tmp_path / "local.jsonl"
    materialize(source, tmp_path, out, prompts=seed_prompts(meta))
    assert json.loads(out.read_text())["prompt_text"] == "test transcript"
    audio.write_bytes(b"bad")
    with pytest.raises(ValueError):
        materialize(source, tmp_path, out, prompts=seed_prompts(meta))


def test_standalone():
    from after_tts.attention_modeling import GMMHMM
    from after_tts.attention_modeling.selection import select_heads

    hmm = GMMHMM.load(ROOT / "qwen-fulltext/hmm.json")
    tracker = hmm.tracker(heads=[[4, 1], [4, 2]])
    for length in (1, 2, 3, 3):
        tracker.update(torch.ones(2, length))
    assert tracker.traceback(2).shape == (2,)
    with pytest.raises(ValueError):
        tracker.update(torch.ones(2, 1))
    rows = torch.rand(hmm.model.num_heads, 4, 3)
    emissions = hmm.emissions(rows)
    assert hmm.viterbi(emissions)[0].shape == rows.shape[:2]
    assert hmm.forward_backward(emissions).posterior.shape == rows.shape
    assert select_heads(hmm, [0.1] * len(rows), top_k=1)


@pytest.mark.parametrize(
    "readout",
    [Calibration.online(i) for i in range(3)] + [Calibration.offline(), Calibration.absolute()],
)
def test_recording(tmp_path, readout):
    import soundfile as sf

    from after_tts.runtime.extraction import ExtractedAttention

    model = model_for()
    path = tmp_path / "sample.wav"
    sf.write(path, torch.zeros(8000).numpy(), 16000)

    def extract(wave, rate, text, language, *, selected_heads):
        assert (len(wave), rate, text, language) == (8000, 16000, "Hi", "en")
        assert selected_heads == tuple(model.checkpoint(readout.variant).config["heads"])
        return ExtractedAttention(
            ("Hi", "<tts_eos>"),
            torch.full((4, 8, 2), 0.5),
            torch.full((8,), 2),
            torch.zeros(8, 4, 128),
        )

    model.extractor = extract
    result = model.align(text="Hi", audio=path, calibration=readout)
    assert result["units"] == ["Hi"]
    (start, ready), (end, done) = result["boundaries"][0]
    assert 0 <= start <= end <= done <= 0.5 and start <= ready <= done
    assert result == model.align(text="Hi", audio=path, calibration=readout)
    if readout == Calibration.offline():
        assert result == model.align(text="Hi", audio=path)
        assert ready == done == 0.5
    assert "adapter" not in vars(model)


def test_captured(tmp_path):
    import numpy as np

    from after_tts.calibration.features import captured
    from after_tts.evaluation import replay_free

    m = model_for()
    cp = m.checkpoint("online-2")
    manifest = tmp_path / "input.jsonl"
    manifest.write_text(json.dumps({"id": "a", "text": "Hi", "language": "en"}))
    path = tmp_path / "data.npz"
    np.savez(
        path,
        profile=m.profile,
        heads=cp.config["heads"],
        ids=["a"],
        offsets=[0, 2],
        context=np.zeros((2, 4, 128)),
        ends=[0.08, 0.16],
        anchors=np.arange(32, dtype=np.float32).reshape(2, 4, 4),
    )
    _, x = next(captured(cp, manifest, path))
    assert x["domain"] == "free" and x["anchor"][0, 0] == 0 and x["residual"][0, 0] == 8
    _, x = next(captured(m.checkpoint("absolute"), manifest, path))
    assert "anchor" not in x and "residual" not in x
    _, prediction = next(replay_free(m, manifest, path, None))
    assert prediction["units"] == ["Hi"] and len(prediction["boundaries"]) == 1


def test_generation():
    from types import SimpleNamespace

    model = model_for()

    def synthesize(task, executor, generation):
        return torch.rand(12), 24000

    model.adapter = SimpleNamespace(profile={"generation": {}}, synthesize=synthesize)
    prompt = VoicePrompt("example.wav", "Hi")
    raw = model.generate("Hi", prompt=prompt)
    model.generate("Hi", prompt=prompt, aci2=True)
    assert torch.equal(raw.audio, model.generate("Hi", prompt=prompt).audio)
    assert not model._checkpoints


def test_generate_features(tmp_path):
    from types import SimpleNamespace

    from after_tts.aci2.attention import AttentionRequest
    from after_tts.evaluation import replay_free
    from after_tts.runtime.capture import save_batch

    m = model_for()
    heads = calibration_heads(m.record)
    layer = heads[0][0] - 1
    indices = [h - 1 for _, h in heads]
    expected = []

    def synthesize(task, executor, generation):
        if executor.capture:
            executor.capture.begin(task["text"], ["H", "i", "<tts_eos>"], 1)
        outputs = []
        for i in range(4):
            query = torch.randn(1, 16, 1, 128)
            key, value = torch.randn(2, 1, 2, 5 + i, 128)
            result = executor(
                AttentionRequest(query, key, value, 128**-0.5),
                layer_index=layer,
                query_positions=[4 + i],
                key_positions=range(4),
                observed_queries=[0],
            )
            # Only the first and third predictions are speech. Skip FILL and EOS.
            if i in (0, 2):
                if executor.capture:
                    executor.capture.commit()
                outputs.append(result["output"][0, indices, 0])
        expected.append(torch.stack(outputs))
        return expected[-1].flatten(), 6400

    m.adapter = SimpleNamespace(profile={"generation": {}}, synthesize=synthesize)
    prompt = VoicePrompt("private.wav", "prompt transcript")
    raw = m.generate("Hi", prompt=prompt)
    assert raw.features is None
    a, b = [m.generate("Hi", prompt=prompt, capture_features=True) for _ in range(2)]
    assert not m._checkpoints
    assert torch.equal(raw.audio, a.audio) and torch.equal(a.audio, b.audio)
    assert torch.equal(a.features.context, expected[0])
    assert a.features.ends.tolist() == [0.08, 0.16]
    assert torch.equal(a.features.anchors, b.features.anchors)
    a.features.save(tmp_path / "one.npz")
    row = json.loads((tmp_path / "one.jsonl").read_text())
    assert row == {"id": "one", "text": "Hi", "language": "en"}
    path = tmp_path / "batch.npz"
    save_batch(path, [("a", a.features), ("b", b.features)])
    for mode in (
        None,
        Calibration.absolute(),
        Calibration.offline(),
        *(Calibration.online(i) for i in range(3)),
    ):
        predictions = list(replay_free(m, path.with_suffix(".jsonl"), path, mode))
        assert [p["id"] for _, p in predictions] == ["a", "b"]
        assert predictions[0][1]["boundaries"] == predictions[1][1]["boundaries"]


def test_capture_traceback():
    from after_tts.runtime.capture import Capture

    capture = Capture({"name": "test"}, [0], "en")
    capture.begin("abc", ["a", "b", "c"], 0)
    # The first frame has a provisional endpoint of zero. The two-step
    # traceback through a discarded action revises it to one.
    for i, (state, ptr) in enumerate(
        [(0, [0, 0, 0]), (1, [0, 0, 1]), (2, [0, 0, 1]), (0, [0, 1, 1])]
    ):
        capture.record(0, torch.tensor([state]), torch.tensor([ptr]), torch.tensor([[i]]))
        if i in (0, 2):
            capture.commit()
    values, paths, _ = capture._layer(0)
    assert values.flatten().tolist() == [0, 2]
    assert paths.squeeze(-1).tolist() == [[0, 1, 1, 1], [2, 2, 2, 2]]


@pytest.mark.parametrize("options", [{"aci2": True}, {"efficient": True}])
def test_capture_conflicts(options):
    m = model_for()
    with pytest.raises(ValueError, match="Feature capture"):
        m.generate("Hi", prompt=VoicePrompt("prompt.wav", "Hi"), capture_features=True, **options)
    assert "adapter" not in vars(m)


def test_no_optional_imports():
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from after_tts.attention_modeling import GMMHMM
from after_tts.aci2 import Controller
for mod in ('after_tts.calibration','after_tts.api','after_tts.models','after_tts.evaluation',
            'after_tts.attention_modeling.fitting','after_tts.__main__','after_tts.aci2.kernels',
            'qwen_tts','cosyvoice','voxcpm','dots_tts'):
    assert mod not in sys.modules, mod
""",
        ],
        check=True,
    )


def test_frame_states():
    from after_tts.attention_modeling.hmm import viterbi_path
    from after_tts.attention_modeling.prefix import frame_states

    transitions = torch.tensor([[0.4, 0.4, 0.2], [0.6, 0.3, 0.1]])
    emissions = torch.randn(2, 7, 6)
    for lag in range(3):
        inputs, residual = frame_states(emissions, transitions, lookahead=lag, offline=False)
        for t in range(7):
            for delay, expected in ((0, inputs), (lag, residual)):
                path, _ = viterbi_path(
                    emissions[:, : t + delay + 1],
                    transitions,
                    max_state_advance=2,
                    last_state="argmax",
                )
                assert torch.equal(expected[t], path[:, t])


def test_reject_swapped_heads(tmp_path):
    m = model_for()
    cp = m.checkpoint("online-1")
    path = tmp_path / "swapped.pt"
    torch.save(dict(cp.payload, config={**cp.config, "heads": cp.config["heads"][::-1]}), path)
    with pytest.raises(ValueError, match="head order"):
        m.replace_checkpoint("online-1", path)
    assert m.checkpoint("online-1") is cp


@pytest.mark.parametrize(
    "options",
    [
        ["--aci2", "--calibration", "online"],
        ["--efficient", "--calibration", "online"],
        ["--calibration", "offline", "--lookahead", "0"],
        ["--calibration", "online-l1"],
        ["--strength", "0.3"],
    ],
)
def test_cli_guard(monkeypatch, options):
    import sys

    from after_tts.__main__ import main

    monkeypatch.setattr(sys, "argv", ["after_tts", "speak", "--model", QWEN, *options])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2


def test_snapshot_weight(tmp_path):
    from after_tts.config import Weights

    repo = tmp_path / "models--org--name"
    base = repo / "snapshots" / "revision"
    base.mkdir(parents=True)
    blob = repo / "blobs" / "digest"
    blob.parent.mkdir()
    blob.touch()
    (base / "llm.pt").symlink_to(blob)
    assert Weights(base, "llm.pt").selected_weight().relative_to(base) == Path("llm.pt")
    outside = tmp_path / "other"
    outside.touch()
    (base / "llm.rl.pt").symlink_to(outside)
    with pytest.raises(ValueError):
        Weights(base, "llm.rl.pt").selected_weight()


def test_cosy_recording_layout():
    from after_tts.models.cosyvoice3.extraction import _pack

    def pack(n, layout):
        return _pack(
            torch.tensor([-1]),
            torch.arange(4),
            torch.tensor([4]),
            torch.arange(5, 5 + n),
            text_layout=layout,
            text_chunk=2,
            speech_chunk=3,
        )

    audio, keys, queries = pack(7, "streaming")
    assert audio.tolist() == [[-1, 0, 1, 5, 6, 7, 2, 3, 8, 9, 10, 4, 11]]
    assert keys == [1, 2, 6, 7, 11] and queries == [2, 3, 4, 7, 8, 9, 11, 12]
    assert pack(2, "fulltext")[1:] == ([1, 2, 3, 4, 5], [5, 6, 7])
    with pytest.raises(ValueError):
        pack(6, "streaming")


def test_qwen_visible_units():
    from after_tts.calibration.features import prefix_coordinates
    from after_tts.calibration.mapping import byte_decoder

    profile = {"family": "qwen3_tts", "input_mode": "streaming"}
    tokens = ["a", "b", "Ġ", "x", "<tts_eos>"]
    bounds, _ = prefix_coordinates(tokens, torch.arange(1, 6), "en", profile)
    assert bounds.tolist() == [1, 1, 2, 3, 5]
    alphabet = {v: k for k, v in byte_decoder().items()}
    word = "".join(alphabet[b] for b in "你".encode())
    tokens = [word[:2], word[2:], "<tts_eos>"]
    for absolute in (False, True):
        bounds, coords = prefix_coordinates(
            tokens, torch.arange(1, 4), "zh", profile, absolute=absolute
        )
        assert bounds.tolist() == [0, 2, 3]
        assert (coords is None) == absolute


def test_streaming_replay_matches_recording(tmp_path):
    from after_tts.calibration.features import captured, features
    from after_tts.calibration.readout import limits
    from after_tts.runtime.capture import Capture
    from after_tts.runtime.extraction import ExtractedAttention

    model = model_for(input_mode="streaming")
    heads = calibration_heads(model.record)
    tracker = Controller(model.hmm, heads=heads, strength=0)
    (layer,) = tracker.selected_by_layer
    tokens = ["a", "b", "Ġ", "x", "<tts_eos>"]
    visible = torch.arange(1, len(tokens) + 1)
    context = torch.zeros(5, 4, 128)
    attention = torch.ones(4, 5, 5).tril()
    attention /= attention.sum(-1, keepdim=True)
    recording = ExtractedAttention(tuple(tokens), attention, visible, context)
    capture = Capture(model.record, model.hmm.indices(heads), "en")
    capture.begin("ab x", tokens, 0)
    for i, width in enumerate(visible):
        end, path = tracker.track_rows(layer, [attention[:, i, :width].log()])
        capture.record(layer, end, path[-1], context[i])
        capture.commit()
    capture.finish(0.4).save(tmp_path / "sample.npz")
    bounds = torch.tensor([1, 1, 2, 3, 5])
    for variant in READOUTS:
        cp = model.checkpoint(variant)
        real = features(lambda *a, **kw: recording, cp, range(400), 1000, "ab x", "en")
        _, free = next(captured(cp, tmp_path / "sample.jsonl", tmp_path / "sample.npz"))
        delay = 5 if cp.net.bidirectional else cp.net.lookahead
        assert torch.equal(limits(free), bounds[(torch.arange(5) + delay).clamp_max(4)])
        assert torch.equal(limits(free), limits(real))
        if not cp.net.absolute:
            assert torch.equal(free["anchor"], real["anchor"])
            assert torch.equal(free["residual"], real["residual"])
        assert timestamps(cp, free) == timestamps(cp, real)

    # A missing prefix must not turn a streaming replay into a full-text readout.
    from dataclasses import replace

    replace(capture.finish(0.4), bounds=None).save(tmp_path / "missing.npz")
    with pytest.raises(ValueError, match="bounds"):
        next(
            captured(
                model.checkpoint("online-0"), tmp_path / "missing.jsonl", tmp_path / "missing.npz"
            )
        )


def test_recording_ignores_unselected_heads_and_eos():
    from after_tts.runtime.extraction import TextAttentionCapture

    capture = TextAttentionCapture(queries=[1, 2], text_keys=[0], tokens=["a"])
    capture.add(0, torch.tensor([[[[1.0], [0.5], [0.0]], [[1.0], [0.0], [0.0]]]]))
    capture.contexts[0] = torch.ones(2, 3)
    result = capture.result(num_layers=1, selected_heads=[0], eos=True)
    assert result.attention.tolist() == [[[1.0]]]
    assert result.contexts.shape == (1, 1, 3)
    with pytest.raises(ValueError, match="mass"):
        capture.result(num_layers=1)
