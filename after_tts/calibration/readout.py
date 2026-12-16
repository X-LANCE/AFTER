"""Shared normalization, sequence prediction and recorded-speech readout."""

import torch

from .decode import decode


def forward(net, stats, context, anchor, residual, lengths, limit, *, dropout=0.0, training=False):
    """Normalize a padded batch. Differences use the same dropout mask at every frame."""
    ctx = (context - stats["context_mean"]) / stats["context_std"]
    if net.training and dropout:
        ctx = ctx * torch.nn.functional.dropout(torch.ones_like(ctx[:, :1]), p=dropout)
    positions = spread = None
    if net.absolute:
        residual = None
    else:
        positions = (anchor - stats["anchor_mean"]) / stats["anchor_std"]
        spread = anchor - anchor.mean(-1, keepdim=True)
        spread = (spread - stats["spread_mean"]) / stats["spread_std"]
    return net(ctx, positions, residual, lengths, limit, spread=spread, pre_cummax=training)


def check_features(cp, x):
    if (
        x["heads"] != cp.config["heads"]
        or x["model"] != cp.config["tts_model_id"]
        or x["variant"] != cp.config["variant"]
    ):
        raise ValueError("Wrong model, variant or head order")
    fields = ["context"] if cp.net.absolute else ["context", "anchor", "residual"]
    if any(x[k].shape[:2] != (len(x["ends"]), 4) for k in fields):
        raise ValueError("Expected aligned four-head features")


def limits(x):
    if "limit" in x:
        return x["limit"]
    return torch.full((len(x["ends"]),), 2.0 * len(x["units"]) + 1)


def predict(net, stats, x):
    return forward(
        net,
        stats,
        x["context"][None],
        None if net.absolute else x["anchor"][None],
        None if net.absolute else x["residual"][None],
        torch.tensor([len(x["ends"])]),
        limits(x)[None],
    )[0]


@torch.inference_mode()
def timestamps(cp, x, *, uncalibrated=False):
    check_features(cp, x)
    y = (
        torch.minimum(x["residual"].mean(-1).clamp_min(0), limits(x)).cummax(0).values
        if uncalibrated
        else predict(cp.net, cp.payload["stats"], x)
    )
    ends = x["ends"].tolist()
    delay = len(ends) if cp.net.bidirectional else cp.net.lookahead
    return decode(y, ends, len(x["units"]), delay)
