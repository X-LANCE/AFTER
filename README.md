<div align="center">

<a href="https://x-lance.github.io/AFTER/">
  <img src="docs/cover.svg" alt="AFTER — Intrinsic Alignment Feedback for Robust and Alignment-Aware Text-to-Speech" width="100%" />
</a>

<a href="https://x-lance.github.io/AFTER/"><img src="docs/project.svg" width="18.6%" height="36" alt="Project page" /></a><a href="https://arxiv.org/abs/2612.21839"><img src="docs/arxiv.svg" width="18.6%" height="36" alt="arXiv:2612.21839" /></a><a href="#agent-setup"><img src="docs/agent.svg" width="18.6%" height="36" alt="Agent setup" /></a><a href="docs/guide.md"><img src="docs/guide.svg" width="18.6%" height="36" alt="User guide" /></a><a href="LICENSE"><img src="docs/license.svg" width="18.6%" height="36" alt="Apache 2.0" /></a>

</div>

Autoregressive text-to-speech (TTS) models can stream high-quality speech
for full-duplex dialogue, yet two challenges remain: reliably synthesizing
difficult or long responses, and tracking how much of a reply was spoken
before an interruption. Addressing both through retraining or fine-tuning is
costly, while a pretrained TTS model’s attention already encodes text–speech
correspondence. **AFTER** uses this intrinsic alignment feedback for robust
decoding (**ACI 2**) and offline or online alignment (**Alignment
Calibration**) while keeping the pretrained model frozen.

![AFTER infers alignment states from attention. ACI 2 guides decoding, and alignment calibration estimates word or character boundaries.](docs/overview.svg)

## Performance

![Speech synthesis and alignment calibration. English WER bars start at 4%. Chinese CER and boundary MAE bars start at zero.](docs/performance.svg)

On the hard subsets of Seed-TTS-Eval, **Attention-Constrained Inference 2
(ACI 2)** reduced English WER by up to **25.7%** and Chinese CER by up to
**45.3%** relative to unconstrained decoding. On Long-TTS-Eval, English WER
fell by up to **45.3%**. Speaker similarity and predicted speech quality
remained comparable, with under **1%** overhead in the fused inference benchmarks.
On recorded and generated speech, offline
**Alignment Calibration** reduced mean boundary error from **293 to 45 ms**
for English words and from **278 to 48 ms** for Chinese characters. With two
speech steps of lookahead, the corresponding errors were **56 and 55 ms**.
These averages give equal weight to the four full-text models in the paper
and the two speech sources.

## Supported models

<table>
  <thead>
    <tr><th>Family</th><th>Model ID</th><th>Input Mode</th><th>ACI 2</th><th>Alignment Calibration</th></tr>
  </thead>
  <tbody>
    <tr>
      <th rowspan="4">Qwen3-TTS</th>
      <td rowspan="2"><a href="https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base">Qwen/Qwen3-TTS-12Hz-1.7B-Base</a></td>
      <td>fulltext</td>
      <td rowspan="2">✓</td>
      <td rowspan="2">✓</td>
    </tr>
    <tr>
      <td>streaming</td>
    </tr>
    <tr>
      <td rowspan="2"><a href="https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base">Qwen/Qwen3-TTS-12Hz-0.6B-Base</a></td>
      <td>fulltext</td>
      <td rowspan="2">✓</td>
      <td rowspan="2">✓</td>
    </tr>
    <tr>
      <td>streaming</td>
    </tr>
    <tr>
      <th rowspan="4">CosyVoice3</th>
      <td rowspan="2"><a href="https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512/blob/main/llm.pt">Fun-CosyVoice3-0.5B-2512</a></td>
      <td>fulltext</td>
      <td rowspan="2">✓</td>
      <td rowspan="2">✓</td>
    </tr>
    <tr>
      <td>streaming</td>
    </tr>
    <tr>
      <td rowspan="2"><a href="https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512/blob/main/llm.rl.pt">Fun-CosyVoice3-0.5B-2512_RL</a></td>
      <td>fulltext</td>
      <td rowspan="2">✓</td>
      <td rowspan="2">✓</td>
    </tr>
    <tr>
      <td>streaming</td>
    </tr>
    <tr>
      <th>VoxCPM2</th>
      <td><a href="https://huggingface.co/openbmb/VoxCPM2">openbmb/VoxCPM2</a></td>
      <td>fulltext</td>
      <td>✓</td>
      <td>✓</td>
    </tr>
    <tr>
      <th rowspan="2">dots.tts</th>
      <td><a href="https://huggingface.co/dots-studio/dots.tts-base">dots-studio/dots.tts-base</a></td>
      <td>fulltext</td>
      <td>✓</td>
      <td>✓</td>
    </tr>
    <tr>
      <td><a href="https://huggingface.co/dots-studio/dots.tts-soar">dots-studio/dots.tts-soar</a></td>
      <td>fulltext</td>
      <td>✓</td>
      <td>✓</td>
    </tr>
  </tbody>
</table>

## Usage

### Agent setup

Copy this prompt into your coding agent.

```text
Clone https://github.com/X-LANCE/AFTER, check out the latest stable
release, and follow docs/guide.md and NOTICE to set up AFTER from scratch.

Check my hardware, recommend a compatible model, and ask me which model
to use and where to run it. Default to full-text input.

Ask if I want the paper’s alignment test data for the four main models
(about 3.5 GB including audio). Confirm large downloads or paid resources
before proceeding.

Create an isolated environment, install dependencies, and verify the
matching weights. Keep my audio local unless I agree otherwise.

Run both ACI 2 speech synthesis and Alignment Calibration with my inputs.
Resolve any issues and show me the results and commands to reproduce them.
```

### Load a model

Follow the [installation guide](docs/guide.md#install-and-run) for one model
family. Download `weights.zip` and `SHA256SUMS` from the [matching release](https://github.com/X-LANCE/AFTER/releases)
and unpack the verified weights in the checkout. The example uses a local
model snapshot in `base/`.
Omit `base` to download the pinned revision on first use.

```python
from after_tts import Calibration, TTS, VoicePrompt

model_id = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
model = TTS.from_pretrained(model_id, input_mode="fulltext", base="base")
```

### Speech synthesis

Use a short reference recording and its exact transcript. Set `language="zh"`
for Mandarin. English is the default.

```python
prompt = VoicePrompt(audio="prompt.wav", text="The sun came out this morning.")
text = "The rain in Spain stays mainly in the plain."

model.generate(text, prompt=prompt).save("original.wav")
model.generate(text, prompt=prompt, aci2=True).save("controlled.wav")
```

For Alignment Calibration on generated speech, [capture features during synthesis](docs/guide.md#capture-generation-features).

### Streaming text input

Change the input mode when loading the model. Pass the complete request to
`generate`. The adapter reveals text incrementally and returns a complete waveform.

```python
streaming = TTS.from_pretrained(model_id, input_mode="streaming", base="base")
result = streaming.generate(text, prompt=prompt, aci2=True)
result.save("streaming.wav")
```

### Alignment Calibration

Pass a recording and its transcript to `model.align` to estimate word or
character boundaries. Offline calibration uses the full recording. Online
calibration simulates a fixed lookahead on the same recording. Both return
all timestamps together.

```python
recording = dict(text="The sun came out this morning.", audio="prompt.wav")
aligned = model.align(**recording)
for unit, ((start, _), (end, _)) in zip(aligned["units"], aligned["boundaries"]):
    print(f"{unit}  {start:.3f}–{end:.3f} s")

online = model.align(**recording, calibration=Calibration.online(lookahead=1))
```

[Batch synthesis](docs/guide.md#synthesize-speech) · [Efficient inference](docs/guide.md#efficient-inference) · [Training](docs/guide.md#fit-on-your-own-recordings) · [Evaluation](docs/guide.md#evaluation) · [Usage terms](NOTICE)

## Evaluation sets

- **extended-en-hard** contains 400 challenging English texts and references
  to the corresponding Seed-TTS-Eval prompts.
- **alignment-test** pairs 1,672 English and Mandarin texts with **Real**
  recording manifests and MFA boundaries, plus **Free** synthetic speech
  from all 11 model and input mode combinations. Each includes 1,672 FLAC
  files with annotations and generation-time feature tracks.

See the [evaluation guide](docs/guide.md#evaluation) for the files and scoring protocol.

## License

The AFTER code, intrinsic alignment parameters, and alignment calibration weights are licensed
under [Apache 2.0](LICENSE). Evaluation data and third-party components
retain their own terms. See [NOTICE](NOTICE).
