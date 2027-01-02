"""Paired bootstrap over validation images. Average interventions before resampling."""

import csv
from pathlib import Path

import torch


d = Path(__file__).parent


def read(p):
    return torch.load(p, weights_only=True, map_location="cpu")


idx = torch.randint(5000, (2000, 5000), generator=torch.Generator().manual_seed(137))
rows = []
for arm in ("choice", "m3"):
    y = read(Path("/mnt/data/moe-routing-v2") / f"{arm}.pt")["y"]
    records = read(d / f"{arm}-per-image.pt")
    extra = read(d / f"{arm}-extra-per-image.pt")
    assert torch.equal(records["native"], extra["native"])
    records.update(extra)
    assert len(records) == 59 and all(t.isfinite().all() for t in records.values())
    ref = records["native"][0]
    for token in [
        "native",
        "bypass",
        "balanced",
        "shuffle_visual",
        "relabel",
        "sub",
        "only",
        "merge",
        "dense_merged",
        "all_mean",
    ]:
        data = torch.stack(
            [v for k, v in records.items() if k == token or k.startswith(token + "_") and k != "merge_0123"]
        )
        correct = (data[:, 0] == y).float()
        delta = 100 * (correct.mean(0) - (ref == y).float())
        lo, hi = delta[idx].mean(1).quantile(torch.tensor([0.025, 0.975])).tolist()
        row = dict(
            model=arm,
            condition=token,
            variants=len(data),
            accuracy=correct.mean().item() * 100,
            delta=delta.mean().item(),
            lo=lo,
            hi=hi,
            visual=(data[:, 1] == y).float().mean().item() * 100,
            mirror=data[:, 3].mean().item() * 100,
            flips=(data[:, 0] != ref).float().mean().item() * 100,
        )
        rows.append({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
with (d / "summary.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
