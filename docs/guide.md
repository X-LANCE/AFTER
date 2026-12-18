# AFTER user guide

AFTER uses a frozen TTS model’s attention for **Attention-Constrained Inference 2
(ACI 2)** and **Alignment Calibration**. Start with one supported model and
the method weights. See [NOTICE](../NOTICE) for usage terms.

## Install and run

Work from the root of a Git clone on Linux with CUDA, libsndfile, FFmpeg and SoX.
Use one Python environment per family. For concurrent synthesis, run one
worker process per model instance. Some upstream adapters replace shared
functions during decoding. Keep the SDK checkouts at the recorded
commits. The wheel includes the YAML presets from `configs/`. Model SDKs
and pretrained weights are separate downloads. Download `weights.zip` and
`SHA256SUMS` from the [release matching your checkout](https://github.com/X-LANCE/AFTER/releases)
into the repository root. The archive contains only AFTER's fitted HMMs
and alignment calibration weights.

```sh
git submodule update --init --recursive
git submodule status --recursive
grep "  weights.zip$" SHA256SUMS | sha256sum -c -
unzip weights.zip
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install '.[test]' torch==2.8.0 torchaudio==2.8.0 transformers==4.57.3 accelerate==1.12.0 einops librosa onnxruntime safetensors sox
python -m after_tts check --model Qwen/Qwen3-TTS-12Hz-1.7B-Base
python -m pytest -q tests
```

This example uses Qwen. Choose a CUDA-enabled PyTorch build appropriate for
your system. For a CPU smoke test of Qwen, pass `device="cpu"` or `--device cpu`.
The reference path needs no FlashAttention installation. Review the upstream
terms before fetching model weights. To prepare for disconnected use, download
the complete pinned snapshot once.

```python
from after_tts import TTS
from huggingface_hub import snapshot_download

model_id = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
model = TTS.from_pretrained(model_id)
snapshot_download(model_id, revision=model.record["revision"], local_dir="base")
```

### Alignment Calibration

Supply the transcript and the path to a mono recording of those words.
Teacher forcing uses the recording as acoustic input. It needs no separate
voice prompt or synthesis step.

```python
from after_tts import TTS, Calibration

model = TTS.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", base="base")
text = "Hello, how are you?"
recorded = model.align(text=text, audio="recording.wav")
for unit, ((start, _), (end, _)) in zip(recorded["units"], recorded["boundaries"]):
    print(unit, start, end)

delayed = model.align(text=text, audio="recording.wav", calibration=Calibration.online(lookahead=1))
```

Each boundary contains an estimate and its earliest readout time on the
recording clock, in seconds. The default is `Calibration.offline()`, which
reads the entire recording. The three online calibrators simulate 0, 1 or 2
speech frames of lookahead on that same recording. They return the results
together. The last real frame supplies any remaining readouts.
Text containing a CJK ideograph defaults to Mandarin, otherwise English.
Pass `language="zh"` or `language="en"` to override this for mixed text.

Alignment Calibration requires the complete transcript. For plain YAML use
`Calibration.from_mapping(yaml.safe_load("mode: online\nlookahead: 1"))`.

### Synthesize speech

```python
from after_tts import TTS, VoicePrompt

model = TTS.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", base="base")
prompt = VoicePrompt(audio="prompt.wav", text="The sun came out this morning.")
text = "Hello, how are you?"
original = model.generate(text, prompt=prompt)
original.save("original.wav")
controlled = model.generate(text, prompt=prompt, aci2=True)
controlled.save("controlled.wav")
```

Synthesis returns a complete waveform and sample rate. Use `strength` and
`tau` with `aci2=True`. For Alignment Calibration, pass an existing
recording and transcript to `model.align`.

For batch synthesis create requests.jsonl. Relative recording paths resolve
beside this file. The seed defaults to 42.

```json
{"language":"en","text":"Hello, how are you?","prompt_audio":"prompt.wav","prompt_text":"The sun came out this morning.","seed":42}
```

```sh
python -m after_tts speak --model Qwen/Qwen3-TTS-12Hz-1.7B-Base --base base --input requests.jsonl --out original
python -m after_tts speak --model Qwen/Qwen3-TTS-12Hz-1.7B-Base --base base --input requests.jsonl --out controlled --aci2
python -m after_tts speak --model Qwen/Qwen3-TTS-12Hz-1.7B-Base --base base --input requests.jsonl --out fused --aci2 --efficient
```

WAVs are numbered from 000000.
Use a fresh directory per trial. The CLI runs from the checkout. In Python
set `repo_root` to the checkout and `bundle` to the extracted weights directory
when working elsewhere. Omitting `base` enables the pinned Hub download.

### Capture generation features

To align generated speech, save the attention features from the original
decoding pass. You can then compare calibration settings without running
the speech model again.

```python
from after_tts import Calibration
from after_tts.evaluation import replay_free

result = model.generate(text, prompt=prompt, capture_features=True)
result.save("demo.wav")
result.features.save("demo.npz")  # also writes demo.jsonl

_, alignment = next(replay_free(model, "demo.jsonl", "demo.npz", Calibration.online(1)))
```

Capture supports one segment per request with eager, unconstrained decoding.
Leave `aci2` and `efficient` off. For a batch, add `--save-features` to
`speak`. The output directory includes `features.npz` and `features.jsonl`
alongside the WAVs. Supply a unique `id` per request or use the default
numbered IDs. The manifest contains the text used for alignment. Add
reference spans to it before using the features for training.

### Other families

Start with Python 3.10 and install this project in a separate environment.
Use the SDK requirements at the pinned commit with these version constraints.

* VoxCPM2 uses torch and torchaudio 2.8.0. Install dependencies with
  `python -m pip install . ./third_party/VoxCPM torch==2.8.0 torchaudio==2.8.0 transformers==4.57.3`.
* dots.tts synthesis requires an indexed CUDA device such as `cuda:0`. Install with `python -m pip install . ./third_party/dots.tts torch==2.8.0 torchaudio==2.8.0 transformers==4.57.3 numpy==2.2.6 importlib-resources==7.1.0 'langcodes[data]==3.5.1' lingua-language-detector==2.1.1 pynini==2.1.7 safetensors==0.8.0 torchdiffeq==0.2.5 WeTextProcessing==1.2.0`.
* CosyVoice3 accepts recordings up to 30 seconds for alignment and feature
  extraction. It needs the nested Matcha-TTS checkout. Use torch and torchaudio
  2.3.1, numpy 1.26.4, transformers 4.51.3, wetext 0.0.4, HyperPyYAML 1.2.3,
  librosa 0.10.2, diffusers 0.29.0, modelscope 1.20.0, lightning 2.2.4,
  hydra-core 1.3.2, conformer 0.3.2, openai-whisper 20231117, x-transformers
  2.11.24, inflect 7.3.1, pyworld 0.3.4, onnx 1.16.0 and a compatible
  onnxruntime-gpu 1.18.0 CUDA build. Consult the pinned SDK requirements
  for build prerequisites. Skip optional DeepSpeed, TensorRT and serving
  packages. For synthesis pass `--wetext wetext` pointing at the ModelScope
  pengzhendong/wetext snapshot containing en/tn and zh/tn FSTs.
  The [CosyVoice3 repository](https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512)
  contains both checkpoints. Base uses `llm.pt` and RL uses `llm.rl.pt`.

## Model and input mode

Use a [Model ID](../README.md#supported-models) with `TTS.from_pretrained`
or `--model`. Set `input_mode` or `--input-mode` to `fulltext` (default) or
`streaming`.

```sh
python -m after_tts check --model Qwen/Qwen3-TTS-12Hz-0.6B-Base --input-mode streaming
python -m after_tts check --model Fun-CosyVoice3-0.5B-2512
python -m after_tts check --model Fun-CosyVoice3-0.5B-2512_RL
```

The checkout’s `configs/` directory takes precedence over the wheel’s
presets. Edit model settings in `configs/models`, training recipes in
`configs/training` and benchmarks in `configs/evaluation`. The model YAML
also stores SHA-256 digests for the HMM and calibrators in `weights.zip`.
You can change inference settings without downloading weights again.

Head pairs in YAML are one-based `[layer, head]`. Tensor
indices are zero-based in layer-major order. All five calibration models use the first four
ACI 2 heads in the listed order.
Each Qwen3-TTS checkpoint uses the same four calibration heads in the same
order in both input modes.
Both dots.tts checkpoints use 16 ACI 2 heads and strength 0.99.

Unconstrained decoding and ACI 2 use eager attention by default. The
Qwen3-TTS subtalker uses SDPA.

### Efficient inference

`efficient=True` or `--efficient` selects native SDPA for unconstrained decoding or dense prefill followed by
split-K Triton control on selected layers for ACI 2. It supports only full text on
Qwen3-TTS 1.7B Base, VoxCPM2, dots.tts Base and SOAR, and CosyVoice3 Base.
It requires CUDA, one sequence, fixed text keys and an append-only KV cache up to
65536 positions. Fused decode requires 0 < strength < 1 and raises if no
decode kernel ran. Use a Triton version compatible with the PyTorch build.

### Standalone algorithms

The following example needs no model SDK or calibration weights.

```python
import torch
from after_tts.attention_modeling import GMMHMM
from after_tts.aci2 import Controller

hmm = GMMHMM.load("weights/qwen-fulltext/hmm.json")
heads = [[4, 1], [4, 2]]
tracker = hmm.tracker(heads=heads)
for length in (1, 2, 3):
    endpoints = tracker.update(torch.ones(2, length))
previous = tracker.traceback(1)
controller = Controller(hmm, heads=heads, strength=0.99, tau=0.01)
rows = torch.rand(hmm.model.num_heads, 4, 3)
emissions = hmm.emissions(rows)
path, scores = hmm.viterbi(emissions)
posterior = hmm.forward_backward(emissions).posterior
```

Use one tracker or controller per request. The controller accepts selected
logits through `control_rows_with_bias`. Supply a zero-based layer index and
rows of shape `[selected heads, visible keys]` in that layer’s configured head order.
It returns a list of logit bias tensors in the supplied query order.
`attention_modeling.fitting.evaluate` computes held-out
`viterbi_hellinger_per_row`. Pass that vector to
`attention_modeling.selection.select_heads` for filtering and H² ranking.

## Fit on your own recordings

Supply a recordings.jsonl with unique id, audio, text and language fields.
Use mono recordings with accurate transcripts. Observe min_duration in the
training file. Each family has one complete YAML file under configs/training,
named after the model's family field. Fitting uses the model's input layout,
reverse KL, row means and per-head updates. The local trainer holds the extracted examples in memory.

```sh
python -m after_tts extract --model Qwen/Qwen3-TTS-12Hz-1.7B-Base --base base --input recordings.jsonl --out attention.pt
python -m after_tts fit --model Qwen/Qwen3-TTS-12Hz-1.7B-Base --input attention.pt --out fit.json --device cpu
python -m after_tts speak --model Qwen/Qwen3-TTS-12Hz-1.7B-Base --base base --input requests.jsonl --out refit --aci2 --hmm fit.json
```

Use `--iterations 1` for a smoke test. A refitted HMM applies to one model
and input mode. Use the original HMM with the supplied calibrators.

### Train an alignment calibrator

Each selected head has its own encoder.
It concatenates the context vector and its first difference, then applies
a 64-unit linear layer, layer normalization and GELU. Relative readouts add
normalized positions, their first differences and deviations from the
four-head mean. All differences start at zero. Online inputs use the
current Viterbi positions. The residual uses the positions confirmed after
the selected lookahead. Offline readout uses the full Viterbi path.

Text input mode and readout latency are independent. For example, load
Qwen3-TTS 1.7B Base with `input_mode="streaming"` and pass
`calibration=Calibration.online(2)` to `align` for two frames of lookahead.
Online calibration uses only the text visible at readout, both for recordings
and for replay of captured generation features.

The two-layer LSTM has 232 units online and 137 units per direction offline.
A two-layer MLP predicts a correction to the mean anchor. The absolute
baseline (`Calibration.absolute()`) uses 232 units, zero lookahead and no
anchors. Each calibrator has fewer than one million parameters.

```sh
python -m after_tts align --model Qwen/Qwen3-TTS-12Hz-1.7B-Base --base base --calibration online --lookahead 0 --uncalibrated --input recordings.jsonl --out viterbi.jsonl
python -m after_tts features --model Qwen/Qwen3-TTS-12Hz-1.7B-Base --base base --calibration online --lookahead 1 --input labeled.jsonl --out features.pt
python -m after_tts train --model Qwen/Qwen3-TTS-12Hz-1.7B-Base --calibration online --lookahead 1 --input features.pt --out local.pt --device cuda:0
python -m after_tts align --model Qwen/Qwen3-TTS-12Hz-1.7B-Base --base base --calibration online --lookahead 1 --checkpoint local.pt --input recordings.jsonl --out local.jsonl
```

Each predicted unit has a start and end event. Each event contains the
estimated time and the time it could be published, in seconds. Missing tail
crossings are finalized at the true end of the recording. The uncalibrated
baseline uses the four-head Viterbi mean. For training add spans, one ordered
[start, end] pair in seconds per unit returned by
`after_tts.calibration.units.output_units(text, language)`.
Train once from random initialization on a mixture of real and generated
examples. For recorded speech, `features` reads audio as above. For generated
speech, supply the original decoding features with `--capture generated.npz`
and a JSONL file containing `id`, `language`, `text` and `spans` per utterance.
The archive contains the scalar profile name (`profile`), four flat head
indices (`heads`), ordered string `ids`, cumulative frame `offsets` starting at
zero, utterance-relative frame `ends` in seconds, and pre-projection weighted
values (`context`, frames × 4 × head dimension). Relative readouts also need
`anchors` (frames × 4 paths × 4 heads), in text coordinates for lookaheads
0, 1, 2 and offline, in that order. For streaming Qwen3-TTS, `bounds`
records the visible text limit at each speech frame. Concatenate the two feature lists before
training. Keep training and validation separate.

```python
import torch
real = torch.load("features.pt", weights_only=True)
free = torch.load("generated.pt", weights_only=True)
torch.save(real + free, "train.pt")
```

Use
disjoint speakers for training, validation and testing, including prompt
speakers. The reference split uses 31,767 recordings and 1,280 generated
examples for training, then 1,920 and 192 respectively for validation.
Use `--validation dev.pt` with features extracted separately in the same
mode to save the epoch with the best mean of the two domain L1 losses.
Without validation the last epoch is saved. Only training frames contribute
to normalization. The frozen TTS model and HMM are never optimized.

The default recipe uses AdamW for 100 epochs with a cosine schedule from
0.001 to 0.00003, weight decay 0.01, batch size 104, gradient clipping at
1.0 and seed 20260810. Context dropout (0.35) uses one mask per sequence
across time. The loss averages framewise absolute coordinate errors within
each utterance and then across utterances. Monotonic decoding is applied only at inference.

## Evaluation

Download the test archives you need and `SHA256SUMS` from the
[matching release](https://github.com/X-LANCE/AFTER/releases). Verify the downloads
with `sha256sum --ignore-missing -c SHA256SUMS` and extract them into the same directory.

| Archive | Contents |
|---|---|
| `extended-en-hard.zip` | 400 English targets and prompt references |
| `alignment-test.zip` | Real and Free manifests, MFA intervals and Free feature tracks |
| `alignment-test-free-<profile>.zip` | 1,672 generated FLAC files for the selected model |
| `alignment-test-float32-<profile>.zip` | Optional correction arrays for exact recovery of the original generated samples |

Use `model.profile` for `<profile>`. The [evaluation preset](../configs/evaluation/alignment.yaml)
lists all 11 profiles.
Replaying Free alignments needs only `alignment-test.zip` and
the method weights. Listening also needs the corresponding FLAC archive.

For Real recordings and English hard prompts, obtain [Seed-TTS-Eval](https://github.com/BytedanceSpeech/seed-tts-eval)
from its [official download link](https://drive.google.com/file/d/1GlSjVfSHkW3-leKKBlfrjuuTGqQ_xaLP/edit). Keep en/wavs and zh/wavs under a common
root. No original recordings or prompt audio are included. The 400 English hard targets comprise 200
TwistList entries and 200 localized repetitions. Supply the English prompt
transcripts from the official metadata keyed by prompt WAV stem. Prompt
digests are verified before synthesis. The calibration test contains 863
English and 809 Mandarin recordings, with MFA word intervals excluding
silences and unknown words. It requires the **target** recordings.

```python
from after_tts.evaluation import materialize, seed_prompts

prompts = seed_prompts("seed/en/meta.lst")
materialize("extended-en-hard/targets.jsonl", "seed", "hard.jsonl", prompts=prompts)
materialize("alignment-test/en.jsonl", "seed", "test.jsonl")
```

### Free audio

Each Free manifest's `audio` path is relative to that manifest. `sha256`
covers the FLAC file. The generated waveform is rounded once to 24-bit
PCM and encoded losslessly at its original sample rate. For bit-exact
float32 samples, extract the optional correction archive alongside the
FLAC files. The following example restores the first English utterance
and checks its little-endian float32 sample digest.

```python
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf

manifest = Path("alignment-test/free/qwen-fulltext/en.jsonl")
row = json.loads(manifest.read_text().splitlines()[0])
path = manifest.parent / row["audio"]
assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]
audio, sample_rate = sf.read(path, dtype="float32")
bits = np.load(path.with_suffix(".npy"), allow_pickle=False)
original = (audio.view("u4") ^ bits).view("f4")
assert hashlib.sha256(original.astype("<f4").tobytes()).hexdigest() == row["pcm_sha256"]
```

### Evaluate Alignment Calibration

Run `align` on each language separately. Use CUDA for reference feature
extraction. CPU replay uses saved features and does not reproduce the
acoustic encoder's device-specific numerical behavior.

```sh
python -m after_tts align --model Qwen/Qwen3-TTS-12Hz-1.7B-Base --base base --input test.jsonl --out offline.jsonl
```

Use the weights and evaluation files from the same release. The paper
reports the original measurements. Updated calibrators and regenerated
CosyVoice3 Base full-text samples can change the scores.

The paper averages four full-text systems (Qwen3-TTS 1.7B Base, CosyVoice3
Base, VoxCPM2 and dots.tts Base). Report the other seven configurations
separately. Real uses one target recording per text.
Compare the first and last predicted boundaries for each MFA word
interval. In Mandarin, one word can span multiple characters. Free uses
the same 1,672 texts with 64 held-out prompt speakers per language, one
synthesis per text per profile (seed 20260810). Its MFA targets follow the
generated speech at text-unit resolution. Average start and end errors over
all reference intervals within each language and domain. For the combined
score, average Real and Free equally within each profile.

```python
import json
from after_tts.evaluation import alignment_scores, summarize

with open("offline.jsonl") as f:
    predictions = {row["id"]: row for row in map(json.loads, f)}
with open("test.jsonl") as f:
    errors = (e for row in map(json.loads, f)
              for e in alignment_scores(row, predictions[row["id"]]))
    print(summarize(errors))
```

For Free, replay the captured weighted values and four Viterbi tracks in
the test bundle. This measures calibration on the original generation
frames. Running `align` on a synthesized waveform would instead measure a
second, teacher-forced pass. The test bundle contains no training examples.

```python
from pathlib import Path
from after_tts import Calibration, TTS
from after_tts.evaluation import alignment_scores, replay_free, summarize

model = TTS.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device="cpu")
root = Path("alignment-test/free") / model.profile
pairs = replay_free(model, root / "en.jsonl", root / "en.npz", Calibration.online(2))
print(summarize(error for row, pred in pairs for error in alignment_scores(row, pred)))
```

Pass `None` in place of `Calibration.online(2)` for the uncalibrated zero-lookahead baseline.
Report boundary MAE in milliseconds and coverage. Real has 9,178 English and
9,620 Chinese reference intervals. Free has 9,182 English and 16,036
Chinese intervals per profile.

### Evaluate speech synthesis

Use `speak --evaluation hard` or `speak --evaluation long` for the benchmark
length limits. Run each configured seed with `--seed` in its own output
directory. Obtain zh-hard and Long-TTS-Eval separately. The Long-TTS-Eval
comparison uses Qwen3-TTS 0.6B streaming, Qwen3-TTS 1.7B in both input modes
and VoxCPM2 with full-text input.

Keep the 68 English and 65 Mandarin utterance IDs specified in the
Long-TTS-Eval protocol. Each trial uses the two recognizers listed in `best`.

```python
from after_tts.evaluation import evaluator, best_error

import yaml

p = yaml.safe_load(open("configs/evaluation/hard-en.yaml"))
score = evaluator(p["engines"]["whisper"], {"checkpoint": "whisper-large-v3"}, "cuda:0")
# Run each evaluator in its own environment and join by utterance ID and seed.
# result = score(task, generated_wav_path)
# percent = best_error(p, ids, [(key, seed, {"whisper": w, "parakeet": n}), ...])
```

The recognizers use Transformers Whisper large-v3, NeMo Parakeet TDT 1.1B
(.nemo file), FunASR Paraformer-zh with zhconv, and Qwen3-ASR-1.7B with
qwen-asr 0.0.6. Use local checkpoints and the exact decoding and normalization
settings in the protocol. best_error selects a complete hypothesis per
trial and divides total edit counts by total reference units. WavLM requires
absolute upstream and speaker file paths, s3prl 0.4.18, and UNISPEECH_ROOT
pointing at [UniSpeech](https://github.com/microsoft/UniSpeech) revision
6112826ac13a4327f4c9a7afa2a505e35b763514. The adapter verifies the ECAPA
source digest. For Long quality add third_party/NISQA to PYTHONPATH and
supply the separately licensed NISQA-TTS checkpoint. Report mean similarity
and quality across trials using the window reductions in the protocol.
