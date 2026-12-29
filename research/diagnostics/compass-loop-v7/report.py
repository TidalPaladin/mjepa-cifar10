"""Collate training and frozen readouts without mixing probe definitions."""

import csv
import json
import statistics
from pathlib import Path


base = Path(__file__).parent
train = json.loads((base / "training.json").read_text())
rows = []
for name, metrics in train.items():
    d = base / name
    data = json.loads((d / "results.json").read_text())
    grids = json.loads((d / "grids.json").read_text())
    fixed = json.loads((d / "fixed-times.json").read_text())
    row = dict(model=name, **metrics)
    for key, values in data.items():
        for metric, value in values.items():
            if metric == "sweeps":
                continue
            row[f"{key}_{metric}"] = value * (100 if metric in ("average", "cls", "visual", "flip") else 1)
    for k, samples in fixed.items():
        row["fixed" + k + "_us"] = statistics.median(samples)
    for grid, v in grids.items():
        for k, us in v["median_us"].items():
            row[f"grid{grid}_exit{k}_us"] = us
    rows.append(row)
with (base / "results.csv").open("w") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
for r in rows:
    print(
        r["model"],
        *[
            round(r[k], 3)
            for k in [
                "peak",
                "final",
                "target_minutes",
                "active_minutes",
                "peak_gib",
                "throughput",
                "fixed2_visual",
                "fixed2_flip",
                "fixed4_average",
                "I2.29_average",
                "I2.29_loops",
                "I2.29_us",
                "I2.29_flip",
                "S2.29_average",
                "fixed4_us",
                "grid8_exit4_us",
                "grid14_exit4_us",
                "grid16_exit4_us",
            ]
        ],
    )
