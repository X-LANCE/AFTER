"""Per-head context encoders and a recurrent text-position readout."""

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class ScalarAligner(nn.Module):
    def __init__(self, head_dim, lookahead=0, absolute=False, *, bidirectional=False):
        super().__init__()
        if lookahead not in (0, 1, 2) or (absolute and lookahead != 0):
            raise ValueError("Unsupported lookahead/absolute combination")
        if bidirectional and (lookahead != 0 or absolute):
            raise ValueError("Offline calibration requires a relative calibrator without lookahead")
        self.lookahead = lookahead
        self.absolute = absolute
        self.bidirectional = bidirectional
        hidden = 137 if bidirectional else 232
        self.head_encoders = nn.ModuleList(
            nn.Sequential(nn.Linear(2 * head_dim, 64), nn.LayerNorm(64), nn.GELU())
            for _ in range(4)
        )
        inputs = 256 if absolute else 268
        self.rnn = nn.LSTM(inputs, hidden, 2, batch_first=True, bidirectional=bidirectional)
        width = hidden * (2 if bidirectional else 1)
        self.head_proj = nn.Sequential(nn.Linear(width, 64), nn.GELU())
        self.output = nn.Linear(64, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def encode(self, contexts, positions, spread):
        def delta(x):
            return torch.diff(x, dim=1, prepend=x[:, :1])

        x = torch.cat((contexts, delta(contexts)), -1)
        x = torch.cat([enc(x[:, :, i]) for i, enc in enumerate(self.head_encoders)], -1)
        if self.absolute:
            return x
        return torch.cat((x, positions, delta(positions), spread), -1)

    def _bounded_positions(self, hidden, target_anchors, limit):
        value = self.output(self.head_proj(hidden)).squeeze(-1)
        if not self.absolute:
            value = value + target_anchors.mean(-1)
        return torch.minimum(value.clamp_min(0), limit[:, None])

    def forward(
        self, contexts, positions, raw_anchors, lengths, limit, *, spread=None, pre_cummax=False
    ):
        steps = torch.arange(contexts.shape[1], device=contexts.device)[None]
        if self.bidirectional:
            packed = pack_padded_sequence(
                self.encode(contexts, positions, spread),
                lengths.detach().cpu(),
                batch_first=True,
                enforce_sorted=False,
            )
            hidden, _ = self.rnn(packed)
            hidden, _ = pad_packed_sequence(
                hidden, batch_first=True, total_length=contexts.shape[1]
            )
        else:
            hidden, _ = self.rnn(self.encode(contexts, positions, spread))
            publish = torch.minimum(steps + self.lookahead, lengths[:, None] - 1).clamp_min(0)
            # Tail targets retain their own anchors while using the final real state.
            hidden = hidden.gather(1, publish[..., None].expand(-1, -1, self.rnn.hidden_size))
        values = self._bounded_positions(hidden, raw_anchors, limit)
        return values if pre_cummax else values.cummax(1).values
