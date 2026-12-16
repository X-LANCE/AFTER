"""Compact reverse-KL scoring for the fitted three-component Gaussian mixture."""

import math

import torch


class CompactReference:
    """Immutable for one fitted model, head selection, and text support.

    Both sink distributions are independent of the state. Only component zero
    moves, with a potentially fractional affine mean and asymmetric sigma.
    The band omits only weights below float32 representability. Construction
    uses the fitted precision and each component's own discrete normalizer.
    """

    @torch.no_grad()
    def __init__(self, model, heads, length, *, support=None):
        support = length if support is None else support
        if not 0 < support <= length:
            raise ValueError("requires positive visible support and three fitted components")
        device = model.alpha.device
        heads = torch.as_tensor(heads, device=device, dtype=torch.long)
        if device.type == "cpu":
            indices = torch.arange(model.num_heads, device=device)[heads]
            means = model.component_means(
                length, support_len=support, head_indices=indices, state_len=support
            )
        else:
            means = model.component_means(length, support_len=support)[heads, :support]
        sigma = model.sigmas[heads]
        weights = model.effective_weights(length, support_len=support)[heads].clamp_min(
            torch.finfo(torch.float32).tiny
        )
        keys = torch.arange(support, device=device, dtype=means.dtype)
        fixed = -(keys - means[:, 0, 1:, None]).div(sigma[:, 1:, None]).square() * 0.5
        self.stationary = (fixed.log_softmax(-1).exp() * weights[:, 1:, None]).sum(1).float()
        mu = means[:, :, 0]
        left, right = model.sigma0_left[heads, None], model.sigma0_right[heads, None]

        def exponent(position):
            delta = position - mu
            return -0.5 * (delta / torch.where(delta < 0, left, right)).square()

        floor = mu.floor().clamp(0, support - 1)
        ceil = mu.ceil().clamp(0, support - 1)
        peak = torch.maximum(exponent(floor), exponent(ceil))
        # A log-weight 110 below the peak rounds to zero even in subnormal float32.
        span = torch.maximum(left, right) * torch.sqrt(2 * (110 - peak))
        radius = min(support, math.ceil(span.max().item()) + 1)
        self.width = min(2 * radius + 1, support)
        self.starts = (floor.long() - radius).clamp(0, support - self.width)
        self.offset = torch.arange(self.width, device=device)
        pos = self.starts[:, :, None] + self.offset
        delta = pos - mu[:, :, None]
        moving_logit = (
            -0.5 * (delta / torch.where(delta < 0, left[:, :, None], right[:, :, None])).square()
        )
        self.moving = (moving_logit.log_softmax(-1).exp() * weights[:, :1, None]).float()
        self.head = torch.arange(heads.numel(), device=device)
        self.keys = torch.arange(support, device=device)
        stationary_in_band = self.stationary[self.head[:, None, None], pos]
        combined = stationary_in_band + self.moving
        # Outside the moving band, mixture entropy is exactly the sink entropy.
        fixed_sum = torch.special.xlogy(self.stationary, self.stationary).sum(-1)
        correction = torch.special.xlogy(combined, combined) - torch.special.xlogy(
            stationary_in_band, stationary_in_band
        )
        self.q_log_q = fixed_sum[:, None] + correction.sum(-1)
        # Relative-density masks need an actual log row even when exp(log q)
        # underflows. Keep means, component log weights and the normalization
        # of the moving row to calculate that row directly, in fitted precision.
        self.fixed_log = torch.logsumexp(fixed.log_softmax(-1) + weights[:, 1:, None].log(), 1)
        self.log_moving_scale = weights[:, :1].log() - moving_logit.logsumexp(-1)
        self.mean = mu
        self.left, self.right = left, right
