"""Visible-prefix Viterbi frontier shared by tracking and attention control."""

import torch

from .hmm import viterbi_step


def advance(previous, emissions, transitions):
    if previous is None:
        scores = torch.full_like(emissions, -torch.inf)
        scores[:, 0] = emissions[:, 0]
        return scores, torch.zeros_like(scores, dtype=torch.long)
    growth = emissions.shape[-1] - previous.shape[-1]
    if growth < 0:
        raise ValueError("Visible key support cannot shrink")
    if growth:
        previous = torch.nn.functional.pad(previous, (0, growth), value=-torch.inf)
    scores, pointers = viterbi_step(previous, transitions.log())
    return scores + emissions, pointers


def traceback(endpoint, pointers):
    states = endpoint
    for ptr in reversed(pointers):
        states = states - ptr.gather(1, states[:, None]).squeeze(1)
    return states


class Tracker:
    def __init__(self, hmm, indices):
        self.hmm = hmm
        self.indices = torch.tensor(indices, device=hmm.transitions.device)
        self.transitions = hmm.transitions[self.indices]
        self.scores = None
        self.history = []

    @torch.no_grad()
    def update(self, row):
        if (
            row.ndim != 2
            or row.shape[0] != len(self.indices)
            or not bool(torch.isfinite(row).all() and (row >= 0).all() and (row.sum(-1) > 0).all())
        ):
            raise ValueError("Expected finite attention [selected_head, visible_key]")
        log_q = self.hmm.model.log_probabilities(row.shape[-1], head_indices=self.indices).float()
        a = row.float() / row.float().sum(-1, keepdim=True)
        self.scores, ptr = advance(self.scores, reverse_kl(a, log_q), self.transitions)
        self.history.append(ptr)
        return self.scores.argmax(-1)

    def traceback(self, lookahead=0):
        if type(lookahead) is not int or not 0 <= lookahead < len(self.history):
            raise ValueError("Lookahead exceeds observed history")
        return traceback(self.scores.argmax(-1), self.history[len(self.history) - lookahead :])


def reverse_kl(row, log_q):
    """Score a copy so the original attention remains untouched."""
    a = row.float().clamp_min(1e-6)
    log_a = (a / a.sum(-1, keepdim=True)).log()
    q = log_q.exp()
    return (q * log_a[:, None]).sum(-1) - (q * log_q).sum(-1)


def frame_states(emissions, transitions, *, lookahead, offline):
    """Return input and residual token states [speech frame, selected head]."""
    if emissions.ndim != 3 or emissions.shape[1] == 0:
        raise ValueError("Expected nonempty [head, frame, token] emissions")
    if offline:
        from .hmm import viterbi_path

        path, _ = viterbi_path(
            emissions, transitions, max_state_advance=transitions.shape[-1] - 1, last_state="argmax"
        )
        return path.T, path.T
    scores = None
    endpoints, pointers = [], []
    for row in emissions.unbind(1):
        scores, ptr = advance(scores, row, transitions)
        endpoints.append(scores.argmax(-1))
        pointers.append(ptr)
    endpoints = torch.stack(endpoints)
    return endpoints, delayed_states(endpoints, pointers, range(len(endpoints)), lookahead)


def delayed_states(endpoints, pointers, steps, lookahead):
    """Trace back across all tracker updates, counting delay in accepted frames."""
    result = []
    for t, step in enumerate(steps):
        end = min(t + lookahead, len(steps) - 1)
        result.append(traceback(endpoints[end], pointers[step + 1 : steps[end] + 1]))
    return torch.stack(result)
