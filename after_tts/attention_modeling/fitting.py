from __future__ import annotations

import copy
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import torch

from after_tts.attention_modeling.gmm import (
    GaussianMixtureParameters,
    _inverse_softplus,
)
from after_tts.attention_modeling.hmm import forward_backward, viterbi_path


@dataclass(frozen=True)
class AttentionSample:
    sample_id: str
    attention: torch.Tensor
    visible_text_lengths: torch.Tensor | None = None
    text_layout: str = "fulltext"

    def validate(self) -> None:
        if self.attention.ndim != 3:
            raise ValueError("attention must have shape [head, speech_step, text_key]")
        if not self.sample_id:
            raise ValueError("sample_id must be non-empty")
        if self.text_layout not in {"fulltext", "streaming"}:
            raise ValueError("text_layout must be fulltext or streaming")
        if self.visible_text_lengths is not None:
            visible = self.visible_text_lengths
            if visible.shape != (self.attention.shape[1],):
                raise ValueError("visible_text_lengths must have shape [speech_step]")
            if bool((visible < 1).any()) or bool((visible > self.attention.shape[-1]).any()):
                raise ValueError("visible text lengths must be within [1, text_key]")
            if bool((visible[1:] < visible[:-1]).any()):
                raise ValueError("visible text lengths must be non-decreasing")
            if int(visible[-1]) != self.attention.shape[-1]:
                raise ValueError("the final speech step must see the complete target text")

    @property
    def resolved_visible_text_lengths(self) -> torch.Tensor:
        if self.visible_text_lengths is not None:
            return self.visible_text_lengths
        return torch.full(
            (self.attention.shape[1],),
            self.attention.shape[-1],
            dtype=torch.long,
            device=self.attention.device,
        )


@dataclass(frozen=True)
class FitConfig:
    text_layout: str = "fulltext"
    min_duration: float | None = None
    affine_regularization: float = 0.0
    stationary_regularization: float = 0.0
    stationary_sigma_regularization: float = 0.0
    sigma0_regularization: float = 0.0
    max_state_advance: int = 1
    asymmetric_sigma0: bool = False
    attention_floor: float = 1e-6
    sigma_floor: float = 0.25
    initial_weights: tuple[float, ...] = (0.8, 0.1, 0.1)
    outer_iterations: int = 20
    m_epochs: int = 3
    learning_rate: float = 0.03
    gradient_clip: float = 10.0
    tolerance: float = 1e-5


@dataclass(frozen=True)
class IterationMetrics:
    iteration: int
    train_log_evidence_per_row: float
    expected_kl_per_row: float
    regularization: float = 0.0
    penalized_score: float = 0.0
    candidate_log_evidence_per_row: float = 0.0
    candidate_regularization: float = 0.0
    candidate_penalized_score: float = 0.0
    accepted_fraction: float = 1.0
    accepted: bool = True
    stop_reason: str = ""
    active_heads: int = 0


def _usable(
    samples: Iterable[AttentionSample],
    num_heads: int | None = None,
    *,
    max_state_advance: int = 1,
) -> list[AttentionSample]:
    if max_state_advance <= 0:
        raise ValueError("max_state_advance must be positive")
    result = []
    for sample in samples:
        sample.validate()
        speech_steps = sample.attention.shape[1]
        text_states = sample.attention.shape[2]
        if text_states - 1 > max_state_advance * (speech_steps - 1):
            raise ValueError(
                f"sample {sample.sample_id} has S={speech_steps}, T={text_states}, "
                f"M={max_state_advance}, so no strict 0-to-T-1 path exists"
            )
        if num_heads is None:
            num_heads = sample.attention.shape[0]
        if sample.attention.shape[0] != num_heads:
            raise ValueError("all samples must have the same number of heads")
        result.append(sample)
    if not result:
        raise ValueError("no samples contain a valid strict monotonic path")
    return result


@torch.no_grad()
def initialize_stationary_parameters(
    model: GaussianMixtureParameters, samples: Iterable[AttentionSample]
) -> None:
    """Initialize start- and end-relative stationary parameters."""

    items = samples
    max_text_len = max(item.attention.shape[-1] for item in items)
    start_histogram = torch.zeros(model.num_heads, max_text_len, device=model.alpha.device)
    second_histogram = torch.zeros_like(start_histogram)
    for item in items:
        attention = item.attention.to(model.alpha.device).float()
        visible = item.resolved_visible_text_lengths.to(model.alpha.device)
        for support_tensor in visible.unique(sorted=True):
            support_len = int(support_tensor)
            rows = torch.nonzero(visible == support_len, as_tuple=False).squeeze(-1)
            subset = attention.index_select(1, rows)[..., :support_len]
            subset = subset / subset.sum(dim=-1, keepdim=True).clamp_min(1e-20)
            histogram = subset.sum(dim=1)
            start_histogram[:, :support_len] += histogram
            if (
                model.reference_length == "visible_prefix"
                or support_len == item.attention.shape[-1]
            ):
                second_histogram[:, :support_len] += histogram.flip(dims=(-1,))
    first = start_histogram.argmax(dim=-1)
    second = second_histogram.argmax(dim=-1)
    first_value = first.float().clamp_min(0.05)
    second_value = second.float().clamp_min(0.05)
    model.raw_constant_1.copy_(_inverse_softplus(first_value))
    model.raw_constant_2.copy_(_inverse_softplus(second_value))


def _sample_head_losses(
    model: GaussianMixtureParameters,
    old_model: GaussianMixtureParameters,
    sample: AttentionSample,
    config: FitConfig,
    device: torch.device,
    *,
    mean_speech_steps: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    attention = sample.attention.to(device)
    # Averaging these per-utterance objectives gives the corpus row mean.
    # For a single-utterance caller its own length is the corpus mean length.
    denominator = attention.shape[1] if mean_speech_steps is None else mean_speech_steps
    if not math.isfinite(denominator) or denominator <= 0:
        raise ValueError("mean_speech_steps must be finite and positive")
    visible = sample.resolved_visible_text_lengths.to(device)
    with torch.no_grad():
        old_emissions = old_model.emissions(
            attention,
            objective="reverse_kl",
            floor=config.attention_floor,
            visible_key_lengths=visible,
        )
        posterior = forward_backward(
            old_emissions,
            old_model.transition_probabilities,
            max_state_advance=old_model.max_state_advance,
        ).posterior
    # Reverse KL contains the entropy of the complete mixture q. Its component
    # responsibilities therefore do not yield the same separable closed-form
    # surrogate, so the M-step directly optimizes posterior-weighted KL(q || A).
    emissions = model.emissions(
        attention,
        objective="reverse_kl",
        floor=config.attention_floor,
        visible_key_lengths=visible,
    )
    loss = -_posterior_weighted_sum(posterior, emissions) / denominator
    regularization = _regularization_per_head(model, config)
    return loss + regularization, posterior


def _regularization_per_head(
    model: GaussianMixtureParameters,
    config: FitConfig,
) -> torch.Tensor:
    affine = config.affine_regularization * ((model.alpha - 1.0).square() + model.beta.square())
    stationary = config.stationary_regularization * model.stationary_parameters.square().sum(dim=-1)
    stationary_sigma = config.stationary_sigma_regularization * model.sigmas[:, 1:].square().sum(
        dim=-1
    )
    sigma0 = config.sigma0_regularization * model.sigma0_effective.square()
    return affine + stationary + stationary_sigma + sigma0


def _posterior_weighted_sum(posterior: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    """Sum over reachable states without evaluating zero times negative infinity."""

    reachable = posterior > 0
    if bool((~torch.isfinite(values[reachable])).any()):
        raise RuntimeError("a reachable HMM state has a non-finite emission")
    return torch.where(reachable, posterior * values, torch.zeros_like(values)).sum(dim=(1, 2))


@torch.no_grad()
def _fit_scores(model, items, floor):
    device = model.alpha.device
    evidence = torch.zeros(model.num_heads, device=device)
    expected = torch.zeros_like(evidence)
    rows = 0
    for sample in items:
        emissions = model.emissions(
            sample.attention.to(device),
            objective="reverse_kl",
            floor=floor,
            visible_key_lengths=sample.resolved_visible_text_lengths.to(device),
        )
        result = forward_backward(
            emissions, model.transition_probabilities, max_state_advance=model.max_state_advance
        )
        evidence += result.log_evidence
        expected -= _posterior_weighted_sum(result.posterior, emissions)
        rows += sample.attention.shape[1]
    return evidence / rows, expected / rows


@torch.no_grad()
def evaluate(model, samples, *, floor=1e-6):
    """Held-out squared Hellinger distance along the reverse-KL Viterbi path."""
    items = _usable(samples, model.num_heads, max_state_advance=model.max_state_advance)
    device = model.alpha.device
    total = torch.zeros(model.num_heads, device=device)
    rows = 0
    for sample in items:
        attention = sample.attention.to(device)
        visible = sample.resolved_visible_text_lengths.to(device)
        emissions = model.emissions(
            attention, objective="reverse_kl", floor=floor, visible_key_lengths=visible
        )
        paths, _ = viterbi_path(
            emissions, model.transition_probabilities, max_state_advance=model.max_state_advance
        )
        h2 = -model.emissions(
            attention, objective="hellinger", floor=floor, visible_key_lengths=visible
        )
        total += h2.gather(2, paths.unsqueeze(-1)).sum((1, 2))
        rows += attention.shape[1]
    return {"viterbi_hellinger_per_row": (total / rows).tolist()}


@torch.no_grad()
def _clip_grad_norm_per_head(model, max_norm: float, active: torch.Tensor) -> torch.Tensor:
    squared = torch.zeros(model.num_heads, device=model.alpha.device)
    for parameter in model.parameters():
        if parameter.grad is not None:
            squared += parameter.grad.reshape(model.num_heads, -1).square().sum(-1)
    norms = squared.sqrt()
    if not bool(torch.isfinite(norms[active]).all()):
        raise RuntimeError("non-finite Head gradient norm")
    scale = (max_norm / (norms + 1e-6)).clamp_max(1) * active
    for parameter in model.parameters():
        if parameter.grad is not None:
            parameter.grad.mul_(scale.reshape((-1,) + (1,) * (parameter.ndim - 1)))
    return norms


@torch.no_grad()
def _freeze_inactive_heads(model, old_model, optimizer, active: torch.Tensor) -> None:
    if bool(active.all()):
        return
    inactive = ~active
    old_state = old_model.state_dict()
    for name, value in model.state_dict().items():
        value[inactive] = old_state[name][inactive]
    for parameter in model.parameters():
        for value in optimizer.state.get(parameter, {}).values():
            if isinstance(value, torch.Tensor) and value.shape == parameter.shape:
                value[inactive] = 0


@torch.no_grad()
def _interpolate_head_state(model, previous, candidate, fractions: torch.Tensor) -> None:
    # Include transition buffers in acceptance and rollback, not just Parameters.
    for name, value in model.state_dict().items():
        fraction = fractions.reshape((-1,) + (1,) * (value.ndim - 1))
        mixed = previous[name] + fraction * (candidate[name] - previous[name])
        value.copy_(
            torch.where(
                fraction == 0,
                previous[name],
                torch.where(fraction == 1, candidate[name], mixed),
            )
        )


def fit_model(
    train_samples: Iterable[AttentionSample],
    config: FitConfig,
    *,
    device: str | torch.device = "cpu",
    progress: Callable[[IterationMetrics], None] | None = None,
) -> tuple[GaussianMixtureParameters, list[IterationMetrics]]:
    if config.outer_iterations < 0:
        raise ValueError("outer_iterations must be nonnegative")
    if config.text_layout not in {"fulltext", "streaming"}:
        raise ValueError("text_layout must be fulltext or streaming")
    if config.min_duration is not None and (
        not math.isfinite(config.min_duration) or config.min_duration < 0
    ):
        raise ValueError("min_duration must be finite and non-negative")
    if config.affine_regularization < 0:
        raise ValueError("affine_regularization must be non-negative")
    if config.stationary_regularization < 0:
        raise ValueError("stationary_regularization must be non-negative")
    if config.stationary_sigma_regularization < 0:
        raise ValueError("stationary_sigma_regularization must be non-negative")
    if config.sigma0_regularization < 0:
        raise ValueError("sigma0_regularization must be non-negative")
    if config.max_state_advance <= 0:
        raise ValueError("max_state_advance must be positive")
    device = torch.device(device)
    items = _usable(train_samples, max_state_advance=config.max_state_advance)
    num_heads = items[0].attention.shape[0]
    model = GaussianMixtureParameters(
        num_heads,
        sigma_floor=config.sigma_floor,
        initial_weights=config.initial_weights,
        max_state_advance=config.max_state_advance,
        asymmetric_sigma0=config.asymmetric_sigma0,
    ).to(device)
    initialize_stationary_parameters(model, items)
    for sample in items:
        if sample.text_layout != config.text_layout:
            raise ValueError("Recording layout differs from fit layout")
        attention = sample.attention.detach().to(device=device, dtype=torch.float64)
        visible = sample.resolved_visible_text_lengths.to(device)
        keys = torch.arange(attention.shape[-1], device=device)
        attention = attention.masked_fill(keys[None, None, :] >= visible[None, :, None], 0)
        mass = attention.sum(-1, keepdim=True)
        if (
            not bool(torch.isfinite(attention).all())
            or bool((attention < 0).any())
            or bool((mass <= 0).any())
        ):
            raise ValueError(
                "attention requires finite nonnegative values and positive visible row mass"
            )
    if config.outer_iterations == 0:
        return model, []
    mean_speech_steps = sum(item.attention.shape[1] for item in items) / len(items)
    history = []
    previous_evidence, previous_expected = _fit_scores(model, items, config.attention_floor)
    previous_regularization = _regularization_per_head(model, config).detach()
    previous_score = previous_evidence.double() - previous_regularization.double()
    active = torch.ones(num_heads, dtype=torch.bool, device=device)

    for outer_iteration in range(config.outer_iterations):
        old_model = copy.deepcopy(model).eval().requires_grad_(False)
        transition_counts = torch.zeros(num_heads, config.max_state_advance + 1, device=device)
        with torch.no_grad():
            for sample in items:
                emissions = old_model.emissions(
                    sample.attention.to(device),
                    objective="reverse_kl",
                    floor=config.attention_floor,
                    visible_key_lengths=sample.resolved_visible_text_lengths.to(device),
                )
                result = forward_backward(
                    emissions,
                    old_model.transition_probabilities,
                    max_state_advance=old_model.max_state_advance,
                )
                transition_counts += result.transition_counts
            model.update_transition_probabilities(transition_counts)
            model.transition_logits[~active] = old_model.transition_logits[~active]

        # A fresh optimizer each outer iteration preserves the existing GEM schedule.
        # Summing independent Head losses gives each Head its single-Head gradient;
        # the scale never depends on the number of active or batched Heads.
        optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
        for _ in range(config.m_epochs):
            for sample in items:
                optimizer.zero_grad(set_to_none=True)
                losses, _ = _sample_head_losses(
                    model,
                    old_model,
                    sample,
                    config,
                    device,
                    mean_speech_steps=mean_speech_steps,
                )
                if not bool(torch.isfinite(losses[active]).all()):
                    raise RuntimeError("non-finite active Head M-step loss")
                torch.where(active, losses, torch.zeros_like(losses)).sum().backward()
                _clip_grad_norm_per_head(model, config.gradient_clip, active)
                optimizer.step()
                _freeze_inactive_heads(model, old_model, optimizer, active)

        candidate = {name: value.detach().clone() for name, value in model.state_dict().items()}
        candidate_evidence, candidate_expected = _fit_scores(model, items, config.attention_floor)
        candidate_regularization = _regularization_per_head(model, config).detach()
        candidate_score = candidate_evidence.double() - candidate_regularization.double()
        if not bool(torch.isfinite(candidate_score).all()):
            raise RuntimeError("non-finite Head acceptance score")
        accepted = active & (candidate_score >= previous_score)
        fractions = active.float()
        final_evidence = torch.where(accepted, candidate_evidence, previous_evidence)
        final_regularization = torch.where(
            accepted, candidate_regularization, previous_regularization
        )
        final_expected = torch.where(
            accepted,
            candidate_expected,
            previous_expected,
        )
        final_score = torch.where(accepted, candidate_score, previous_score)

        for fraction in (0.5, 0.25, 0.125, 0.0625, 0.03125):
            pending = active & ~accepted
            if not bool(pending.any()):
                break
            fractions[pending] = fraction
            _interpolate_head_state(model, old_model.state_dict(), candidate, fractions)
            evidence, expected = _fit_scores(model, items, config.attention_floor)
            regularization = _regularization_per_head(model, config).detach()
            score = evidence.double() - regularization.double()
            if not bool(torch.isfinite(score).all()):
                raise RuntimeError("non-finite Head backtracking score")
            passed = pending & (score >= previous_score)
            final_evidence = torch.where(passed, evidence, final_evidence)
            final_regularization = torch.where(passed, regularization, final_regularization)
            final_expected = torch.where(
                passed,
                expected,
                final_expected,
            )
            final_score = torch.where(passed, score, final_score)
            accepted |= passed

        fractions[~accepted] = 0
        _interpolate_head_state(model, old_model.state_dict(), candidate, fractions)
        relative_change = (final_score - previous_score).abs() / previous_score.abs().clamp_min(
            1e-8
        )
        active_before = active
        active = active & accepted & (relative_change >= config.tolerance)
        if outer_iteration + 1 == config.outer_iterations:
            active.zero_()
        record = IterationMetrics(
            iteration=outer_iteration,
            train_log_evidence_per_row=float(final_evidence.mean()),
            expected_kl_per_row=float(final_expected.mean()),
            regularization=float(final_regularization.mean()),
            penalized_score=float(final_score.mean()),
            candidate_log_evidence_per_row=float(candidate_evidence.mean()),
            candidate_regularization=float(candidate_regularization.mean()),
            candidate_penalized_score=float(candidate_score.mean()),
            accepted_fraction=float(fractions[active_before].mean()),
            accepted=bool(accepted[active_before].all()),
            stop_reason="all_heads_stopped" if not bool(active.any()) else "",
            active_heads=int(active.sum()),
        )
        history.append(record)
        if progress is not None:
            progress(record)
        previous_evidence = final_evidence
        previous_expected = final_expected
        previous_regularization = final_regularization
        previous_score = final_score
        if not bool(active.any()):
            break
    return model, history
