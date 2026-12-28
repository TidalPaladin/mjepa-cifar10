"""Post-hoc comparison to random assignment with exactly the same exit histogram."""

import csv
from pathlib import Path

import torch


root = Path("/mnt/data/j-label-free-exits-v2")
pred = torch.load("/mnt/data/j-exits/probes/extra/validation.pt", weights_only=True)
correct = torch.stack([pred["outputs"][i][0] == pred["labels"] for i in (0, 1, 2, 4)])
data = torch.load(root / "paired.pt", weights_only=True)
assert torch.equal(data["A"]["routed"], correct[3])
with (root / "allocation.csv").open("w", newline="") as file:
    w = csv.writer(file, lineterminator="\n")
    w.writerow(["key", "measured", "random_expected", "gain_pp", "disagreements_with_prior_fixed_predictions"])
    for k, v in data.items():
        c = v["count"] - 1
        hist = c.bincount(minlength=4)
        measured = v["routed"].double().mean().item() * 100
        random = (correct.double().mean(1) * hist).sum().item() / 50
        mismatch = (v["routed"] != correct[c, torch.arange(len(c))]).sum().item()
        print(k, round(measured, 3), round(random, 3), round(measured - random, 3), mismatch)
        w.writerow([k, measured, random, measured - random, mismatch])
