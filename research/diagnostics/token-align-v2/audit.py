"""Post-hoc measurement checks for empty masks and weak signal visibility."""

import csv
from pathlib import Path

import torch
from torch.nn import functional as F


dest = Path(__file__).resolve().parent


def auc(x, y):
    y = y.sort().values
    return float((torch.searchsorted(y, x) + torch.searchsorted(y, x, right=True)).double().mean() * 50 / len(x))


rows = []
for grid in [14, 16]:
    x, m, n = torch.load(dest / "pets" / f"{grid}.pt", weights_only=True, map_location="cpu")
    gen = torch.Generator().manual_seed(417)

    def rand(k):
        return torch.randint(k, (len(x),), generator=gen)[n:]

    cx, cy = rand(grid * 4 - 8) + 4, rand(grid * 4 - 8) + 4
    weak = rand(2) == 0
    gray = x[n:].float().mean(1) / 255

    def avg(k):
        return F.avg_pool2d(gray[:, None], k, 1).squeeze(1)

    i = torch.arange(len(gray))
    ref = avg(9)[i, cy - 4, cx - 4]
    sigma = (
        (F.avg_pool2d(gray[:, None].square(), 9, 1)[:, 0][i, cy - 4, cx - 4] - ref.square())
        .clamp_min(0)
        .sqrt()
        .clamp_min(0.04)
    )
    center = gray[i, cy, cx]
    # Diagnostic upper bound on access to metadata: position and polarity known.
    sign = torch.where(center > 0.5, -1.0, 1.0)
    neg = (center - ref) * sign / sigma
    yy, xx = torch.meshgrid(torch.arange(-4, 5), torch.arange(-4, 5), indexing="ij")
    width = 1.5 * (rand(2) + 1)
    spot = torch.exp(-(xx.square() + yy.square()) / (2 * (width[:, None, None] / 2.355) ** 2))
    local = gray[i[:, None, None], cy[:, None, None] + yy, cx[:, None, None] + xx]
    amplitude = torch.where(weak, 0.5, 1.5) * sigma * sign
    target = (local + amplitude[:, None, None] * spot).clamp(0, 1)
    pos = (target[:, 4, 4] - target.mean((1, 2))) * sign / sigma
    keep = (m[n:] == 1).flatten(1).any(1)
    for arm in "jg":
        data = torch.load(dest / f"{arm}-{grid}-outcomes.pt", map_location="cpu", weights_only=True)
        assert torch.equal(data["weak"], weak)
        for k in ["raw", "r32", "r64", "age", "strength", "both"]:
            t = torch.stack(
                [
                    data["results"][p, k]
                    for p in ["123-750", "1234-250", "1234-750", "1234-front", "1234-late", "12334-500"]
                ]
            )
            iou = t[:, 0] / t[:, 1].clamp_min(1)
            assert iou[:, ~keep].eq(0).all()
            rows.append(
                dict(
                    grid=grid,
                    arm=arm,
                    method=k,
                    nonempty=int(keep.sum()),
                    iou_nonempty=round(iou[:, keep].mean().item() * 100, 4),
                    oracle_weak_auc=auc(pos[weak], neg[weak]),
                    oracle_strong_auc=auc(pos[~weak], neg[~weak]),
                )
            )
with (dest / "audit.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
