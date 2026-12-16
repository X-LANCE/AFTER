from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ForwardBackwardResult:
    log_evidence: torch.Tensor
    posterior: torch.Tensor
    forward_scores: torch.Tensor
    backward_scores: torch.Tensor
    transition_counts: torch.Tensor


def _validate(
    emissions: torch.Tensor,
    max_state_advance: int,
    *,
    require_last_token: bool = True,
) -> tuple[int, int, int]:
    if emissions.ndim != 3:
        raise ValueError("emissions must have shape [head, speech_step, text_state]")
    heads, speech_steps, text_states = emissions.shape
    if heads <= 0 or speech_steps <= 0 or text_states <= 0:
        raise ValueError("all emission dimensions must be positive")
    if max_state_advance <= 0:
        raise ValueError("max_state_advance must be positive")
    if require_last_token and text_states - 1 > max_state_advance * (speech_steps - 1):
        raise ValueError("strict monotonic paths require T-1 <= max_state_advance * (S-1)")
    if bool(torch.isnan(emissions).any()):
        raise ValueError("emissions must not contain NaN")
    return heads, speech_steps, text_states


def _transition_logs(
    emissions: torch.Tensor,
    transition_probabilities: torch.Tensor,
    max_state_advance: int,
) -> torch.Tensor:
    heads = emissions.shape[0]
    expected_shape = (heads, max_state_advance + 1)
    if transition_probabilities.shape != expected_shape:
        raise ValueError(
            f"transition_probabilities must have shape [head, {max_state_advance + 1}]"
        )
    if bool((transition_probabilities <= 0).any()) or not torch.allclose(
        transition_probabilities.sum(dim=-1),
        torch.ones(heads, device=emissions.device, dtype=emissions.dtype),
        atol=1e-5,
        rtol=1e-5,
    ):
        raise ValueError("transition probabilities must be positive and sum to one")
    return transition_probabilities.to(device=emissions.device, dtype=emissions.dtype).log()


def forward_backward(
    emissions: torch.Tensor,
    transition_probabilities: torch.Tensor,
    *,
    max_state_advance: int = 1,
    last_state: str = "last_token",
) -> ForwardBackwardResult:
    """Bounded-advance smoothing from state zero, with fixed or free terminal state.

    ``any`` sums over all terminal states; it does not choose a MAP endpoint.
    The default retains the strict last-token contract used by HMM fitting.
    """

    if last_state not in {"last_token", "any"}:
        raise ValueError("last_state must be last_token or any")
    _, speech_steps, _ = _validate(
        emissions, max_state_advance, require_last_token=last_state == "last_token"
    )
    transition_logs = _transition_logs(emissions, transition_probabilities, max_state_advance)
    forward = torch.full_like(emissions, -torch.inf)
    forward[:, 0, 0] = emissions[:, 0, 0]
    for step in range(1, speech_steps):
        previous = forward[:, step - 1]
        candidates = []
        for advance in range(max_state_advance + 1):
            candidate = torch.full_like(previous, -torch.inf)
            if advance == 0:
                candidate.copy_(previous)
            else:
                candidate[:, advance:] = previous[:, :-advance]
            candidate += transition_logs[:, advance, None]
            candidates.append(candidate)
        forward[:, step] = emissions[:, step] + torch.logsumexp(
            torch.stack(candidates, dim=0), dim=0
        )

    backward = torch.full_like(emissions, -torch.inf)
    if last_state == "any":
        backward[:, -1, :] = 0.0
    else:
        backward[:, -1, -1] = 0.0
    for step in range(speech_steps - 2, -1, -1):
        next_scores = emissions[:, step + 1] + backward[:, step + 1]
        candidates = []
        for advance in range(max_state_advance + 1):
            candidate = torch.full_like(next_scores, -torch.inf)
            if advance == 0:
                candidate.copy_(next_scores)
            else:
                candidate[:, :-advance] = next_scores[:, advance:]
            candidate += transition_logs[:, advance, None]
            candidates.append(candidate)
        backward[:, step] = torch.logsumexp(torch.stack(candidates, dim=0), dim=0)

    evidence = forward[:, -1].logsumexp(-1) if last_state == "any" else forward[:, -1, -1]
    if bool((~torch.isfinite(evidence)).any()):
        raise RuntimeError(
            "at least one head has no finite strict monotonic path"
            if last_state == "last_token"
            else "at least one head has no finite monotonic path to the terminal set"
        )
    posterior = (forward + backward - evidence[:, None, None]).exp()
    counts = []
    for advance in range(max_state_advance + 1):
        if advance == 0:
            source = forward[:, :-1, :]
            target_emissions = emissions[:, 1:, :]
            target_backward = backward[:, 1:, :]
        else:
            source = forward[:, :-1, :-advance]
            target_emissions = emissions[:, 1:, advance:]
            target_backward = backward[:, 1:, advance:]
        count = (
            (
                source
                + transition_logs[:, advance, None, None]
                + target_emissions
                + target_backward
                - evidence[:, None, None]
            )
            .exp()
            .sum(dim=(1, 2))
        )
        counts.append(count)
    transition_counts = torch.stack(counts, dim=-1)
    return ForwardBackwardResult(evidence, posterior, forward, backward, transition_counts)


def viterbi_step(
    scores: torch.Tensor, transition_logs: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return best predecessor scores and advances, preferring smaller tied advances."""
    candidates = []
    for advance in range(transition_logs.shape[-1]):
        candidate = torch.full_like(scores, -torch.inf)
        if advance == 0:
            candidate.copy_(scores)
        else:
            candidate[:, advance:] = scores[:, :-advance]
        candidates.append(candidate + transition_logs[:, advance, None])
    return torch.stack(candidates).max(dim=0)


def viterbi_path(
    emissions: torch.Tensor,
    transition_probabilities: torch.Tensor,
    *,
    max_state_advance: int = 1,
    last_state: str = "last_token",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return best paths starting at state zero, with fixed or maximizing endpoints."""

    if last_state not in {"last_token", "argmax"}:
        raise ValueError("last_state must be last_token or argmax")
    heads, speech_steps, text_states = _validate(
        emissions, max_state_advance, require_last_token=last_state == "last_token"
    )
    transition_logs = _transition_logs(emissions, transition_probabilities, max_state_advance)
    scores = torch.full(
        (heads, text_states),
        -torch.inf,
        dtype=emissions.dtype,
        device=emissions.device,
    )
    scores[:, 0] = emissions[:, 0, 0]
    backpointers: list[torch.Tensor] = []
    for step in range(1, speech_steps):
        best_scores, choices = viterbi_step(scores, transition_logs)
        scores = best_scores + emissions[:, step]
        backpointers.append(choices)

    endpoint = (
        scores.argmax(-1)
        if last_state == "argmax"
        else torch.full((heads,), text_states - 1, device=emissions.device, dtype=torch.long)
    )
    final_scores = scores.gather(1, endpoint[:, None]).squeeze(1)
    if not bool(torch.isfinite(final_scores).all()):
        raise ValueError("Viterbi terminal state is unreachable")
    path = torch.empty((heads, speech_steps), dtype=torch.long, device=emissions.device)
    path[:, -1] = endpoint
    head_indices = torch.arange(heads, device=emissions.device)
    for step in range(speech_steps - 1, 0, -1):
        choice = backpointers[step - 1][head_indices, path[:, step]]
        path[:, step - 1] = path[:, step] - choice
    return path, final_scores
