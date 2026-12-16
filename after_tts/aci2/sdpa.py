"""SDPA output with selected-row observation through the shared tensor contract."""

import torch
from torch.nn import functional as F


class SDPABackend:
    """Native attention for unconstrained synthesis and dots.tts feature extraction."""

    def __call__(self, r):
        r.validate()
        sdk_mask, blocked, is_causal = None, None, r.is_causal
        if r.mask is not None or (r.is_causal and r.query.shape[2] != r.key.shape[2]):
            mask = r.additive_mask.to(r.query.dtype)
            blocked = torch.isneginf(mask).all(dim=-1, keepdim=True)
            sdk_mask = mask.masked_fill(blocked, 0)
            is_causal = False
            # A differentiable mask must stay explicit even when its values are zero.
            native_visibility = not mask.requires_grad
            if native_visibility and bool((mask == 0).all()):
                sdk_mask = None
            elif native_visibility and r.query.shape[2] == r.key.shape[2]:
                causal = torch.ones(
                    r.query.shape[2], r.key.shape[2], device=r.query.device, dtype=torch.bool
                ).tril()
                expected = torch.zeros_like(causal, dtype=r.query.dtype).masked_fill(
                    ~causal, -torch.inf
                )
                if torch.equal(mask, expected.expand_as(mask)):
                    sdk_mask, is_causal = None, True
        groups = r.query.shape[1] // r.key.shape[1]
        # HF's native SDPA uses GQA when the mask can be omitted, and repeats
        # KV for an explicit mask. Preserve that path for every baseline head.
        torch_version = tuple(int(part) for part in torch.__version__.split("+")[0].split(".")[:2])
        native_gqa = sdk_mask is None and groups > 1 and torch_version >= (2, 5)
        sdk_options = {"enable_gqa": True} if native_gqa else {}
        output = F.scaled_dot_product_attention(
            r.query,
            r.key if native_gqa else r.key.repeat_interleave(groups, dim=1),
            r.value if native_gqa else r.value.repeat_interleave(groups, dim=1),
            attn_mask=sdk_mask,
            dropout_p=r.dropout,
            scale=r.scale,
            is_causal=is_causal,
            **sdk_options,
        )
        return {"output": output if blocked is None else output.masked_fill(blocked, 0)}
