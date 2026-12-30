"""Estimate the effect of the second warm-up on the matched-time comparison."""

import csv
from pathlib import Path

import numpy as np


root = Path(__file__).resolve().parent
records = list(csv.DictReader((root / "curves.csv").open()))
limit = max(float(r["active_seconds"]) for r in records if r["case"] == "r0")
with (root / "restart.csv").open("w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        [
            "case",
            "epoch_resumed",
            "seconds_for_resumed_epoch",
            "median_other_warm_epochs_s",
            "excess_s",
            "adjusted_minutes",
            "adjusted_at_r0_time",
        ]
    )
    for name, epoch in [("r2", 36), ("r4", 32)]:
        t, a = np.array([(r["active_seconds"], r["accuracy"]) for r in records if r["case"] == name], float).T
        assert len(t) == 50 and (np.diff(t) > 0).all()
        dt = np.diff(t)
        normal = np.median(np.delete(dt, epoch - 2))
        extra = dt[epoch - 2] - normal
        adjusted = t.copy()
        adjusted[epoch - 1 :] -= extra
        w.writerow([name, epoch, dt[epoch - 2], normal, extra, adjusted[-1] / 60, np.interp(limit, adjusted, a)])
