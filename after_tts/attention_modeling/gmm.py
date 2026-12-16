from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def _inverse_softplus(value: torch.Tensor) -> torch.Tensor:
    return value + torch.log(-torch.expm1(-value))


class GaussianMixtureParameters(nn.Module):
    """One moving Gaussian per head, mixed with two stationary sinks."""

    def __init__(
        self,
        num_heads: int,
        *,
        sigma_floor: float = 0.25,
        initial_weights: tuple[float, ...] = (0.8, 0.1, 0.1),
        max_state_advance: int = 1,
        asymmetric_sigma0: bool = False,
    ) -> None:
        super().__init__()
        if num_heads <= 0:
            raise ValueError("num_heads must be positive")
        if sigma_floor <= 0 or not math.isfinite(sigma_floor):
            raise ValueError("sigma_floor must be finite and positive")
        if max_state_advance <= 0:
            raise ValueError("max_state_advance must be positive")
        weights = torch.tensor(initial_weights, dtype=torch.float32)
        if (
            weights.shape != (3,)
            or bool((weights <= 0).any())
            or not torch.isclose(weights.sum(), torch.tensor(1.0))
        ):
            raise ValueError("initial_weights must contain three positive values summing to one")

        self.num_heads = int(num_heads)
        self.sigma_floor = float(sigma_floor)
        self.max_state_advance = int(max_state_advance)
        self.asymmetric_sigma0 = bool(asymmetric_sigma0)
        self.reference_length = "visible_prefix"
        self.alpha = nn.Parameter(torch.ones(num_heads))
        self.beta = nn.Parameter(torch.zeros(num_heads))
        self.raw_constant_1 = nn.Parameter(_inverse_softplus(torch.full((num_heads,), 0.25)))
        self.raw_constant_2 = nn.Parameter(_inverse_softplus(torch.full((num_heads,), 0.25)))
        initial_sigma = torch.tensor([2.0, 1.0, 1.0]) - self.sigma_floor
        self.raw_sigma = nn.Parameter(
            _inverse_softplus(initial_sigma).expand(num_heads, -1).clone()
        )
        if self.asymmetric_sigma0:
            self.raw_sigma0_left = nn.Parameter(
                _inverse_softplus(initial_sigma[0]).expand(num_heads).clone()
            )
        else:
            self.register_parameter("raw_sigma0_left", None)
        logits = weights.log().expand(num_heads, -1).clone()
        self.weight_logits = nn.Parameter(logits)
        self.register_buffer(
            "transition_logits",
            torch.zeros(num_heads, self.max_state_advance + 1),
        )

    @property
    def weights(self) -> torch.Tensor:
        return self.weight_logits.softmax(dim=-1)

    @property
    def sigmas(self) -> torch.Tensor:
        return F.softplus(self.raw_sigma) + self.sigma_floor

    @property
    def sigma0_left(self) -> torch.Tensor:
        if not self.asymmetric_sigma0:
            return self.sigmas[:, 0]
        return F.softplus(self.raw_sigma0_left) + self.sigma_floor

    @property
    def sigma0_right(self) -> torch.Tensor:
        return self.sigmas[:, 0]

    @property
    def sigma0_effective(self) -> torch.Tensor:
        """RMS scale used by scalar sigma0 ranking and regularization."""

        return (0.5 * (self.sigma0_left.square() + self.sigma0_right.square())).sqrt()

    @property
    def transition_probabilities(self) -> torch.Tensor:
        return self.transition_logits.softmax(dim=-1)

    @torch.no_grad()
    def update_transition_probabilities(self, counts: torch.Tensor) -> None:
        expected_shape = (self.num_heads, self.max_state_advance + 1)
        if counts.shape != expected_shape or bool((counts < 0).any()):
            raise ValueError(
                "transition counts must be non-negative with shape "
                f"[head, {self.max_state_advance + 1}]"
            )
        probabilities = counts / counts.sum(dim=-1, keepdim=True).clamp_min(1e-20)
        self.transition_logits.copy_(probabilities.clamp_min(1e-20).log())

    @property
    def stationary_parameters(self) -> torch.Tensor:
        first = F.softplus(self.raw_constant_1)
        second = F.softplus(self.raw_constant_2)
        return torch.stack((first, second), dim=-1)

    def component_means(
        self,
        key_len: int,
        *,
        support_len: int | None = None,
        head_indices: torch.Tensor | None = None,
        state_len: int | None = None,
    ) -> torch.Tensor:
        """Return [head, state, component] means using the fitted reference endpoints."""

        reference_len = self.reference_key_len(key_len, support_len)
        state_len = reference_len if state_len is None else state_len
        if not 0 <= state_len <= reference_len:
            raise ValueError("state_len must be within [0, reference length]")
        needs_training_guard = state_len != reference_len or (
            head_indices is not None and self.alpha.device.type == "cpu"
        )
        training = (
            needs_training_guard
            and torch.is_grad_enabled()
            and any(p.requires_grad for p in self.parameters())
        )
        if state_len != reference_len and training:
            # Preserve reductions through the full state axis during training.
            return self.component_means(
                key_len, support_len=support_len, head_indices=head_indices
            )[:, :state_len]
        if head_indices is not None and (self.alpha.device.type != "cpu" or training):
            # Preserve CUDA's existing full-shape path and repeated-head gradients.
            return self.component_means(
                key_len, support_len=support_len, state_len=state_len
            ).index_select(0, head_indices)
        key_len = reference_len
        states = torch.arange(state_len, dtype=self.alpha.dtype, device=self.alpha.device)
        slope = (key_len - self.alpha - self.beta) / max(key_len - 1.0, 1.0)
        beta = self.beta
        if head_indices is not None:
            slope = slope.index_select(0, head_indices)
            beta = beta.index_select(0, head_indices)
        affine = slope[:, None] * states[None, :] + beta[:, None]
        stationary = self.stationary_parameters
        if head_indices is not None:
            stationary = stationary.index_select(0, head_indices)
        first = stationary[:, 0, None].expand(-1, state_len)
        second = (key_len - 1.0 - stationary[:, 1, None]).expand(-1, state_len)
        return torch.stack((affine, first, second), dim=-1)

    def reference_key_len(self, key_len: int, support_len: int | None = None) -> int:
        """Use the visible prefix or the full key length, as fitted."""

        if support_len is None:
            support_len = key_len
        if not 1 <= support_len <= key_len:
            raise ValueError("support_len must be within [1, key_len]")
        return support_len if self.reference_length == "visible_prefix" else key_len

    def component_log_probabilities(
        self,
        key_len: int,
        *,
        support_len: int | None = None,
        head_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return discrete Gaussian log probabilities [head, state, component, key]."""

        if support_len is None:
            support_len = key_len
        if not 1 <= support_len <= key_len:
            raise ValueError("support_len must be within [1, key_len]")
        means = self.component_means(key_len, support_len=support_len, head_indices=head_indices)
        sigmas = self.sigmas
        sigma_left, sigma_right = self.sigma0_left, self.sigma0_right
        if head_indices is not None:
            # Select before allocating the quadratic state-by-key intermediates.
            sigmas = sigmas.index_select(0, head_indices)
            sigma_left = sigma_left.index_select(0, head_indices)
            sigma_right = sigma_right.index_select(0, head_indices)
        keys = torch.arange(support_len, dtype=means.dtype, device=means.device)
        offsets = keys[None, None, None, :] - means[..., None]
        logits = -(offsets / sigmas[:, None, :, None]).square() / 2.0
        if self.asymmetric_sigma0:
            sigma0 = torch.where(
                offsets[:, :, 0, :] < 0,
                sigma_left[:, None, None],
                sigma_right[:, None, None],
            )
            sigma0_logits = -(offsets[:, :, 0, :] / sigma0).square() / 2.0
            logits = torch.cat(
                (sigma0_logits[:, :, None, :], logits[:, :, 1:, :]),
                dim=2,
            )
        return logits.log_softmax(dim=-1)

    def effective_weights(
        self,
        key_len: int,
        *,
        support_len: int | None = None,
    ) -> torch.Tensor:
        """Return mixture weights after gating the true EOS sink on partial prefixes."""

        if support_len is None:
            support_len = key_len
        if not 1 <= support_len <= key_len:
            raise ValueError("support_len must be within [1, key_len]")
        weights = self.weights
        if self.reference_length == "visible_prefix" or support_len == key_len:
            return weights
        active = torch.tensor((1.0, 1.0, 0.0), dtype=weights.dtype, device=weights.device)
        gated = weights * active[None, :]
        return gated / gated.sum(dim=-1, keepdim=True).clamp_min(1e-20)

    def log_probabilities(
        self,
        key_len: int,
        *,
        support_len: int | None = None,
        head_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return mixture log probabilities with shape [head, state, key]."""

        component_log_probs = self.component_log_probabilities(
            key_len,
            support_len=support_len,
            head_indices=head_indices,
        )
        log_weights = (
            self.effective_weights(
                key_len,
                support_len=support_len,
            )
            .clamp_min(torch.finfo(torch.float32).tiny)
            .log()
        )
        if head_indices is not None:
            log_weights = log_weights.index_select(0, head_indices)
        return torch.logsumexp(
            component_log_probs + log_weights[:, None, :, None],
            dim=2,
        )

    def normalized_attention(self, attention: torch.Tensor, floor: float) -> torch.Tensor:
        if attention.ndim != 3:
            raise ValueError("attention must have shape [head, speech_step, key]")
        if attention.shape[0] != self.num_heads:
            raise ValueError("attention head count does not match parameters")
        if floor <= 0 or not math.isfinite(floor):
            raise ValueError("floor must be finite and positive")
        work = attention.float().clamp_min(float(floor))
        return work / work.sum(dim=-1, keepdim=True)

    def emissions(
        self,
        attention: torch.Tensor,
        *,
        objective: str,
        floor: float = 1e-6,
        visible_key_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return negative-KL HMM emission scores [head, speech_step, state]."""

        if visible_key_lengths is not None:
            if visible_key_lengths.shape != (attention.shape[1],):
                raise ValueError("visible_key_lengths must have shape [speech_step]")
            visible = visible_key_lengths.to(device=attention.device, dtype=torch.long)
            key_len = attention.shape[-1]
            if bool((visible < 1).any()) or bool((visible > key_len).any()):
                raise ValueError("visible key lengths must be within [1, key]")
            if bool((visible[1:] < visible[:-1]).any()):
                raise ValueError("visible key lengths must be non-decreasing")
            result = torch.full(
                (attention.shape[0], attention.shape[1], key_len),
                -torch.inf,
                dtype=torch.float32,
                device=attention.device,
            )
            for support_tensor in visible.unique(sorted=True):
                support_len = int(support_tensor)
                rows = torch.nonzero(visible == support_len, as_tuple=False).squeeze(-1)
                subset = attention.index_select(1, rows)[..., :support_len]
                normalized = self.normalized_attention(subset, floor)
                log_attention = normalized.log()
                log_q = self.log_probabilities(
                    key_len,
                    support_len=support_len,
                )[:, :support_len]
                if objective == "reverse_kl":
                    q = log_q.exp()
                    values = torch.einsum("htj,hsj->hst", q, log_attention)
                    values -= (q * log_q).sum(dim=-1)[:, None, :]
                elif objective == "hellinger":
                    values = (
                        torch.einsum(
                            "hsj,htj->hst",
                            normalized.sqrt(),
                            (0.5 * log_q).exp(),
                        )
                        - 1.0
                    )
                else:
                    raise ValueError("objective must be 'reverse_kl' or 'hellinger'")
                for local_row, source_row in enumerate(rows.tolist()):
                    result[:, source_row, :support_len] = values[:, local_row]
            return result

        normalized = self.normalized_attention(attention, floor)
        log_attention = normalized.log()
        log_q = self.log_probabilities(normalized.shape[-1])

        if objective == "reverse_kl":
            q = log_q.exp()
            q_log_a = torch.einsum("htj,hsj->hst", q, log_attention)
            q_log_q = (q * log_q).sum(dim=-1)[:, None, :]
            return q_log_a - q_log_q
        if objective == "hellinger":
            # -H^2(a, q) = sum_j sqrt(a_j q_j) - 1.
            return torch.einsum("hsj,htj->hst", normalized.sqrt(), (0.5 * log_q).exp()) - 1.0
        raise ValueError("objective must be 'reverse_kl' or 'hellinger'")

    def export(self):
        stationary = self.stationary_parameters
        tensors = {
            "alpha": self.alpha,
            "beta": self.beta,
            "start_mean": stationary[:, 0],
            "end_offset": stationary[:, 1],
            "sigmas": self.sigmas,
            "weights": self.weights,
            "transition_probabilities": self.transition_probabilities,
        }
        if self.asymmetric_sigma0:
            tensors["sigma0_left"] = self.sigma0_left
        return {
            "reference_length": self.reference_length,
            **{k: v.detach().cpu().tolist() for k, v in tensors.items()},
        }

    @classmethod
    @torch.no_grad()
    def from_export(cls, values, *, heads, sigma_floor, device="cpu"):
        """Load a three-component model. sigmas[:, 0] is the right-hand width."""

        def tensor(key, *dims):
            t = torch.as_tensor(values[key], dtype=torch.float32, device=device)
            if t.shape != (heads, *dims) or not torch.isfinite(t).all():
                raise ValueError(f"Invalid HMM parameter {key}")
            return t

        def probabilities(key, width):
            t = tensor(key, width)
            if (t < 0).any() or not torch.allclose(t.sum(-1), torch.ones_like(t[:, 0]), atol=1e-5):
                raise ValueError(f"Invalid probabilities for {key}")
            return t

        width = len(values["transition_probabilities"][0])
        transitions = probabilities("transition_probabilities", width)
        if (transitions <= 0).any():
            raise ValueError("Transition probabilities must be positive")
        model = cls(
            heads,
            sigma_floor=sigma_floor,
            max_state_advance=width - 1,
            asymmetric_sigma0="sigma0_left" in values,
        ).to(device)
        model.reference_length = values["reference_length"]
        if model.reference_length not in ("full_text", "visible_prefix"):
            raise ValueError("Unknown text support")
        model.alpha.copy_(tensor("alpha"))
        model.beta.copy_(tensor("beta"))
        for raw, key in [
            (model.raw_constant_1, "start_mean"),
            (model.raw_constant_2, "end_offset"),
        ]:
            offset = tensor(key)
            if (offset < 0).any():
                raise ValueError("Stationary offsets must be nonnegative")
            raw.copy_(_inverse_softplus(offset.clamp_min(1e-20)))
        # Rounded FP32 exports can land exactly on the softplus floor.
        floor = model.alpha.new_tensor(sigma_floor)
        minimum = torch.nextafter(floor, model.alpha.new_tensor(torch.inf))

        def load_width(raw, value):
            if (value < floor).any():
                raise ValueError("Gaussian width below the configured floor")
            raw.copy_(_inverse_softplus(value.clamp_min(minimum) - floor))

        load_width(model.raw_sigma, tensor("sigmas", 3))
        if model.asymmetric_sigma0:
            load_width(model.raw_sigma0_left, tensor("sigma0_left"))
        model.weight_logits.copy_(probabilities("weights", 3).clamp_min(1e-20).log())
        model.transition_logits.copy_(transitions.log())
        return model.eval().requires_grad_(False)
