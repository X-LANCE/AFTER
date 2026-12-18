"""Text-attention evidence, independent of fitting and Dataset storage."""

import math
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

import torch


def resample(waveform, source_rate, target_rate):
    if source_rate != target_rate:
        from scipy.signal import resample_poly

        divisor = math.gcd(source_rate, target_rate)
        waveform = resample_poly(waveform, target_rate // divisor, source_rate // divisor)
    return waveform.astype("float32", copy=False)


@dataclass(frozen=True)
class ExtractedAttention:
    tokens: tuple[str, ...]
    attention: torch.Tensor
    visible_text_lengths: torch.Tensor
    contexts: torch.Tensor | None = None  # prediction, selected head, pre-o_proj channel


class TextAttentionCapture:
    """Select prediction queries and normalize their ordered text-key support."""

    def __init__(self, *, queries, text_keys, tokens):
        self.queries = torch.as_tensor(queries, dtype=torch.long)
        self.text_keys = torch.as_tensor(text_keys, dtype=torch.long)
        self.tokens = tuple(tokens)
        for positions in (self.queries, self.text_keys):
            if positions.ndim != 1 or not positions.numel() or bool((positions < 0).any()):
                raise ValueError("attention coordinates must be nonempty nonnegative vectors")
            if bool((positions[1:] <= positions[:-1]).any()):
                raise ValueError("attention coordinates must be strictly increasing")
        if len(self.tokens) != self.text_keys.numel():
            raise ValueError("text token labels must cover the selected keys")
        self.layers = {}
        self.contexts = {}

    @contextmanager
    def selected_values(self, layers, heads_per_layer, selected_heads):
        """Capture selected weighted values before projection in checkpoint order."""

        def hook(slot, head):
            def save(module, inputs):
                values = inputs[0][0].unflatten(-1, (heads_per_layer, -1))
                self.contexts[slot] = (
                    values[:, head]
                    .index_select(0, self.queries.to(values.device))
                    .detach()
                    .float()
                    .cpu()
                )

            return save

        with ExitStack() as stack:
            for slot, h in enumerate(selected_heads or ()):
                layer, head = divmod(h, heads_per_layer)
                handle = layers[layer].self_attn.o_proj.register_forward_pre_hook(hook(slot, head))
                stack.callback(handle.remove)
            yield

    def discrete(self, model, layers, paired, selected_heads):
        """Discrete codecs predict EOS after the last speech frame."""
        with self.selected_values(layers, model.config.num_attention_heads, selected_heads):
            output = model(
                inputs_embeds=paired.inputs_embeds,
                attention_mask=paired.attention_mask,
                output_attentions=True,
                return_dict=True,
                use_cache=False,
            )
        for index, attention in enumerate(output.attentions):
            self.add(index, attention)
        return self.result(num_layers=len(layers), selected_heads=selected_heads, eos=True)

    def add(self, layer_index, attention):
        if layer_index in self.layers:
            raise ValueError("attention layer was captured twice")
        if attention.ndim != 4 or attention.shape[0] != 1:
            raise ValueError("paired extraction requires batch-one attention")
        selected = attention[0].index_select(1, self.queries.to(attention.device))
        selected = selected.index_select(2, self.text_keys.to(attention.device))
        self.layers[layer_index] = selected.detach().float().cpu()

    def observe(self, event):
        self.add(event.layer_index, event.result["attention_weights"])

    def result(self, *, num_layers, selected_heads=None, eos=False):
        if set(self.layers) != set(range(num_layers)):
            raise ValueError("model execution did not capture every attention layer")
        visible = self.text_keys.cpu()[None, :] <= self.queries.cpu()[:, None]
        lengths = visible.sum(dim=-1)
        if bool((lengths == 0).any()) or int(lengths[-1]) != len(self.tokens):
            raise ValueError("prediction queries must see text and end with complete text")
        contexts = None
        if selected_heads is None:
            raw = torch.cat([self.layers[i] for i in range(num_layers)])
        else:
            frames = len(lengths) - int(eos)
            visible, lengths = visible[:frames], lengths[:frames]
            width = self.layers[0].shape[0]
            raw = torch.stack([self.layers[h // width][h % width, :frames] for h in selected_heads])
            contexts = torch.stack(
                [self.contexts[i][:frames] for i in range(len(selected_heads))], 1
            )
        if not torch.isfinite(raw).all() or bool((raw < 0).any()):
            raise ValueError("model returned invalid attention probabilities")
        if bool((raw.masked_select(~visible[None]) != 0).any()):
            raise ValueError("model attention exposes future text keys")
        mass = raw.sum(dim=-1)
        if bool((mass <= 0).any()):
            raise ValueError("prediction query has no text attention mass")
        return ExtractedAttention(self.tokens, raw / mass[..., None], lengths, contexts)
