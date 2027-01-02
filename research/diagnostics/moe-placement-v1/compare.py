"""Paired uncertainty conditional on the fitted probes and checkpoints."""

import csv
from pathlib import Path

import torch


base = Path(__file__).parent
data = {
    k: torch.load(base / f"{k}.pt", weights_only=True, map_location="cpu") for k in ["j", "choice", "core", "suffix"]
}
y = data["choice"]["y"]
idx = torch.randint(len(y), (2000, len(y)), generator=torch.Generator().manual_seed(137))


def measures(d):
    assert torch.equal(d["y"], y)
    scores = (d["preds"] == y).float() * 100
    return {
        "combined": scores[3],
        "visual": scores[7],
        "mirror": 100 * d["spatial"][3, 0],
        "margin": d["spatial"][3, 1],
    }


rows = []
for k in ["core", "suffix"]:
    for ref in ["choice", "j"]:
        for name, a in measures(data[k]).items():
            delta = a - measures(data[ref])[name]
            lo, hi = delta[idx].mean(1).quantile(torch.tensor([0.025, 0.975])).tolist()
            rows.append(dict(arm=k, ref=ref, metric=name, delta=delta.mean().item(), lo=lo, hi=hi))
with (base / "paired.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
