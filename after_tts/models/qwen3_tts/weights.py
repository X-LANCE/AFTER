def load_model(base, *, device, dtype):
    from qwen_tts import Qwen3TTSModel

    wrapper = Qwen3TTSModel.from_pretrained(
        str(base), device_map=str(device), dtype=dtype, attn_implementation="eager"
    )
    if wrapper.model.tts_model_type != "base":
        raise ValueError("Expected a Qwen3-TTS Base model")
    wrapper.model.speaker_encoder.register_forward_pre_hook(_speaker_input)
    wrapper.model.eval().requires_grad_(False)
    return wrapper


def _speaker_input(module, inputs):
    # SDK model.dtype may describe trainable Transformer parameters. The speaker
    # encoder owns its input precision independently of that Transformer.
    parameter = next(module.parameters())
    return (inputs[0].to(device=parameter.device, dtype=parameter.dtype), *inputs[1:])
