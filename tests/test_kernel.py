import os

import pytest
import torch

from after_tts import TTS
from after_tts.aci2 import Controller
from after_tts.aci2.attention import AttentionExecutor, AttentionRequest
from after_tts.aci2.eager import EagerBackend


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton requires CUDA")
@pytest.mark.parametrize(
    "name",
    [
        "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        "dots-studio/dots.tts-base",
        "dots-studio/dots.tts-soar",
        "openbmb/VoxCPM2",
        "Fun-CosyVoice3-0.5B-2512",
    ],
)
@torch.inference_mode()
def test_decode(name):
    torch.manual_seed(17)
    model = TTS.from_pretrained(
        name, bundle=os.environ.get("AFTER_WEIGHTS", "weights"), device="cuda"
    )
    native, fast = (Controller(model.hmm, **model.record["aci2"]) for _ in range(2))
    fast.efficient = True
    backend = EagerBackend()
    ref, opt = AttentionExecutor(backend, native), AttentionExecutor(backend, fast)
    heads = native.heads_per_layer
    dim = 64 if model.record["family"] == "cosyvoice3" else 128
    keys = list(range(3, 70))

    def rand(h, n):
        return torch.randn(1, h, n, dim, device="cuda")

    errors = []
    for step in range(4):
        length = 80 + step
        for layer in native.selected_by_layer:
            request = AttentionRequest(rand(heads, 1), rand(2, length), rand(2, length), dim**-0.5)
            args = {
                "layer_index": layer,
                "query_positions": [length - 1],
                "key_positions": keys,
                "observed_queries": [0],
            }
            a = ref(request, **args)["output"]
            b = opt(request, **args)["output"]
            errors.append(float((a - b).abs().max()))
            torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-4)
            torch.testing.assert_close(
                native._batched_scores[layer], fast._batched_scores[layer], atol=1e-4, rtol=2e-4
            )
            assert torch.equal(native._batched_states[layer], fast._batched_states[layer])
    assert fast.decode_kernel is not None
    print(name, "maximum absolute output error", max(errors))
