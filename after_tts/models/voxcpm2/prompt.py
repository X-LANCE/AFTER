"""Official VoxCPM2 continuation prompts and their text/audio prediction coordinates."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PromptLayout:
    target_text: range
    prompt_text: range = range(0)
    prompt_queries: range = range(0)


class ContinuationPrompt:
    def __init__(self, model, task, *, track):
        self.text = task["text"]
        self.arguments = {
            "prompt_text": task["prompt_text"],
            "prompt_wav_path": str(task["prompt_audio"]),
        }

        if not track:
            return
        prompt_ids = model.text_tokenizer(task["prompt_text"])
        combined_ids = model.text_tokenizer(task["prompt_text"] + task["text"])
        if not prompt_ids or combined_ids[: len(prompt_ids)] != prompt_ids:
            raise ValueError(
                "continuation requires a nonempty prompt ending at a text-token boundary"
            )
        self.prompt_tokens = len(prompt_ids)
        self.text_tokens = len(combined_ids) + 1  # <audio_start> belongs to the target span

    def layout(self, text_mask, feature_mask):
        prefix_length = text_mask.shape[1]
        positions = torch.arange(prefix_length, device=text_mask.device)
        expected = (positions < self.text_tokens)[None]
        if (
            prefix_length <= self.text_tokens
            or not torch.equal(text_mask.bool(), expected)
            or not torch.equal(feature_mask.bool(), ~expected)
        ):
            raise ValueError("continuation requires text followed by prompt audio patches")
        return PromptLayout(
            range(self.prompt_tokens, self.text_tokens),
            range(self.prompt_tokens),
            range(self.text_tokens - 1, prefix_length - 1),
        )
