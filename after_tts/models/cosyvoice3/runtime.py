import torch

from after_tts.models.base import Runtime


class CosyVoiceRuntime(Runtime):
    def load(self, weights, inference, device):
        weight = weights.selected_weight()
        from cosyvoice.cli.cosyvoice import AutoModel

        from after_tts.models.cosyvoice3.frontend import local_wetext_snapshot

        if torch.device(device).type != "cuda" or not inference["wetext"]:
            raise ValueError("CosyVoice3 synthesis requires CUDA and a local WeText snapshot")
        # Preserve SDK audio-module precision; set the LLM dtype explicitly below.
        with local_wetext_snapshot(inference["wetext"]), torch.cuda.device(device):
            device = torch.device("cuda", torch.cuda.current_device())
            self.model = AutoModel(
                model_dir=str(weights.base), load_trt=False, load_vllm=False, fp16=False
            )
        # SDK threads and ONNX sessions must use the worker's explicit device.
        self.model.model.device = self.model.frontend.device = device
        self.model.frontend.speech_tokenizer_session.set_providers(
            [("CUDAExecutionProvider", {"device_id": device.index})]
        )
        self.model.model.flow.to(device)
        self.model.model.hift.to(device)
        self.model.model.llm_context = torch.cuda.stream(torch.cuda.Stream(device))
        if self.model.frontend.text_frontend != "wetext":
            raise ValueError("CosyVoice3 did not load the declared WeText frontend")
        # AutoModel already loaded llm.pt from this snapshot.
        if weight.name != "llm.pt":
            self.model.model.llm.load_state_dict(
                torch.load(weight, map_location="cpu", weights_only=True), strict=True
            )
        self.model.model.llm = self.model.model.llm.to(
            device=self.model.model.device, dtype=self.dtype
        ).eval()

    def synthesize(self, task, executor):
        from after_tts.models.cosyvoice3.attention import (
            DEFAULT_INSTRUCTION,
            install_attention,
            target_text_generator,
        )

        model, config = self.model, self.inference
        segments = list(model.frontend.text_normalize(task["text"], split=True, text_frontend=True))
        if not segments or any(not isinstance(s, str) or not s for s in segments):
            raise ValueError("CosyVoice3 frontend removed the target text")
        prompt_text = task["prompt_text"]
        if "<|endofprompt|>" not in prompt_text:
            prompt_text = DEFAULT_INSTRUCTION + prompt_text
        outputs = []
        groups = (
            [[segment] for segment in segments]
            if config["text_layout"] == "fulltext"
            else [segments]
        )
        if executor.capture is not None and len(groups) != 1:
            raise ValueError("Capture one CosyVoice3 segment at a time")
        for group in groups:
            ids = torch.cat([model.frontend._extract_text_token(s)[0].flatten() for s in group])
            target_count = 1 + ids.numel()
            if executor.capture is not None:
                tokens = model.frontend.tokenizer.tokenizer.convert_ids_to_tokens(ids.tolist())
                executor.capture.begin("".join(group), tokens + ["<tts_eos>"], 0)
            text = group[0] if config["text_layout"] == "fulltext" else target_text_generator(group)
            context = install_attention(
                model.model.llm,
                executor,
                text_layout=config["text_layout"],
                target_token_count=target_count,
                silent_tokens=model.model.silent_tokens,
            )
            with context:
                if config["text_layout"] == "streaming":
                    # The SDK convenience entrypoint concatenates text with a string;
                    # its frontend and generation core accept the streaming iterator.
                    inputs = model.frontend.frontend_zero_shot(
                        text,
                        prompt_text,
                        str(task["prompt_audio"]),
                        model.sample_rate,
                        "",
                    )
                    outputs.extend(model.model.tts(**inputs, stream=False, speed=1.0))
                else:
                    outputs.extend(
                        model.inference_zero_shot(
                            text,
                            prompt_text,
                            str(task["prompt_audio"]),
                            stream=False,
                            text_frontend=False,
                        )
                    )
        return torch.cat([torch.as_tensor(o["tts_speech"]).reshape(-1) for o in outputs]), int(
            model.sample_rate
        )
