"""Paired validation-image bootstrap conditional on the trained weights and fitted probes."""

import csv
from pathlib import Path

import numpy as np
import torch


base = Path(__file__).parent
rng = np.random.default_rng(42)
with (base / "paired.csv").open("w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["pair", "weights", "probe", "delta_pp", "lower95_pp", "upper95_pp", "left_only", "right_only"])
    for suffix in ("", "-ema"):
        scores = {
            k: torch.load(base / f"{k}{suffix}-scores.pt", map_location="cpu", weights_only=True) for k in "aijuvt"
        }
        y = scores["a"]["labels"]
        assert len(y) == 5000 and all(torch.equal(s["labels"], y) for s in scores.values())
        for a, b in ["tj", "vu", "ua", "va", "ui", "vi", "ta", "ja"]:
            for probe in ("8cls", "8mean", "12cls", "12mean"):
                d = ((scores[a][probe].argmax(1) == y).int() - (scores[b][probe].argmax(1) == y).int()).numpy()
                n = np.bincount(d + 1, minlength=3)
                c = rng.multinomial(len(y), n / len(y), 20000)
                ci = np.quantile((c[:, 2] - c[:, 0]) * 100 / len(y), [0.025, 0.975])
                w.writerow(
                    [a + " minus " + b, suffix[1:] or "online", probe, round(d.mean() * 100, 4), *ci, n[2], n[0]]
                )
