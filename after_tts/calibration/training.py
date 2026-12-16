import itertools

import numpy as np
import torch

from .readout import check_features, forward, limits


def target(ends, spans):
    """Interpolate the coordinate at real audio endpoints. Right-limit at ties."""
    times = [0.0] + [t for a, b in spans for t in (a, b)] + [float(ends[-1])]
    if any(a > b for a, b in itertools.pairwise(times)) or not np.isfinite(times).all():
        raise ValueError("Spans must be ordered, finite and within the recording")
    return torch.tensor(np.interp(ends.numpy(), times, np.arange(len(times))), dtype=torch.float32)


def _statistics(samples, net):
    fields = ["context"] if net.absolute else ["context", "anchor", "spread"]
    stats = {}
    for field in fields:
        total = squares = count = 0
        for x in samples:
            v = x["anchor" if field == "spread" else field].double()
            if field == "spread":
                v = v - v.mean(-1, keepdim=True)
            total += v.sum(0)
            squares += v.square().sum(0)
            count += len(v)
        mean = total / count
        stats[field + "_mean"] = mean.float()
        stats[field + "_std"] = (
            (squares / count - mean.square()).clamp_min(0).sqrt().float().clamp_min(1e-5)
        )
    return stats


def train(
    cp,
    examples,
    output,
    *,
    validation=(),
    device="cpu",
    epochs,
    batch_size,
    seed,
    learning_rate,
    final_rate,
    weight_decay,
    dropout,
    clip,
):
    """Fit from scratch. Select by domain-balanced validation L1 when supplied."""
    from torch.nn.utils.rnn import pad_sequence

    if not examples or min(epochs, batch_size) < 1:
        raise ValueError("Positive training budget and input required")

    def prepare(x):
        check_features(cp, x)
        if len(x["spans"]) != len(x["units"]):
            raise ValueError("Supply one span per unit")
        return dict(x, target=target(x["ends"], x["spans"]))

    train_rows = [prepare(x) for x in examples]
    dev = {}
    for x in validation:
        dev.setdefault(x.get("domain", "real"), []).append(prepare(x))
    torch.manual_seed(seed)
    net = cp.new_network().to(device)
    stats = _statistics(train_rows, net)
    norm = {k: v.to(device) for k, v in stats.items()}
    opt = torch.optim.AdamW(net.parameters(), lr=learning_rate, weight_decay=weight_decay)

    def costs(batch):
        def pad(key):
            return pad_sequence([x[key] for x in batch], batch_first=True).to(device)

        lengths = torch.tensor([len(x["ends"]) for x in batch], device=device)
        y = pad("target")
        pred = forward(
            net,
            norm,
            pad("context"),
            None if net.absolute else pad("anchor"),
            None if net.absolute else pad("residual"),
            lengths,
            pad_sequence([limits(x) for x in batch], batch_first=True).to(device),
            dropout=dropout if net.training else 0,
            training=True,
        )
        mask = torch.arange(y.shape[1], device=device)[None] < lengths[:, None]
        return ((pred - y).abs() * mask).sum(1) / lengths

    @torch.no_grad()
    def validation_loss():
        net.eval()
        return (
            torch.stack(
                [
                    torch.cat(
                        [costs(rows[i : i + batch_size]) for i in range(0, len(rows), batch_size)]
                    ).mean()
                    for rows in dev.values()
                ]
            )
            .mean()
            .item()
        )

    best = float("inf")
    for epoch in range(epochs):
        net.train()
        fraction = 0.5 * (1 + np.cos(np.pi * epoch / max(1, epochs - 1)))
        opt.param_groups[0]["lr"] = final_rate + fraction * (learning_rate - final_rate)
        order = np.random.default_rng(seed + epoch).permutation(len(train_rows))
        for batch in np.array_split(order, (len(order) + batch_size - 1) // batch_size):
            opt.zero_grad(set_to_none=True)
            costs([train_rows[i] for i in batch]).mean().backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), clip, error_if_nonfinite=True)
            opt.step()
        if dev:
            score = validation_loss()
            if not np.isfinite(score):
                raise ValueError("Non-finite validation loss")
            if score >= best:
                continue
            best = score
        elif epoch + 1 < epochs:
            continue
        model = {k: v.detach().cpu() for k, v in net.state_dict().items()}
        torch.save({"config": cp.config, "model": model, "stats": stats}, output)
