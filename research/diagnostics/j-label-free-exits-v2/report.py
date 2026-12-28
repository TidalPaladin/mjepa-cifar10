"""Validate sweep coverage, compare paired validation outcomes and summarize timing."""

import csv
import json
from pathlib import Path

import numpy as np
import torch


root = Path("/mnt/data/j-label-free-exits-v2")


def write(name, rows):
    with (root / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def interval(a, b):
    # Paired, image-level normal interval for the mean difference.
    d = (a.double() - b.double()).numpy() * 100
    r = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
    return (d.mean(), d.mean() - r, d.mean() + r)


data = torch.load(root / "paired.pt", weights_only=True)
timings = []
for file in sorted(root.glob("time-*-*.json")):
    block = json.loads(file.read_text())
    for k, t in block.items():
        assert sum(t["hist"]) == t["images"] and len(t["sweeps"]) == 3
        timings.append(dict(key=k, **t, saved=100 * (1 - t["us"] / block["A"]["us"])))
write("timings.csv", timings)
times = {r["key"]: r for r in timings if r["batch"] == 512}
rows = []
scores = list(csv.DictReader((root / "scores.csv").open()))
for r in scores:
    k = r["key"]
    t = times[k]
    o = data[k]
    assert abs(o["count"].double().mean().item() - t["loops"]) < 1e-7
    # Include frozen prototype centers as deployed parameters.
    params = 0 if k == "A" else 3 * (384 * 384 + 768)
    if k[0] in "JKM":
        params += 3 * (384 * 64 + 64 + 64 + 1)
    if k[0] in "LM":
        params += 3 * (387 * 64 + 64 + 64 + 1) + 64 * 384
    if k[0] == "I":
        params += 6 * 385 * 64
    if k[0] == "S":
        params += 3 * 385 * 10
    row = dict(**r, us=t["us"], saved=t["saved"], loops=t["loops"], params=params, hist=t["hist"])
    row["lost"] = int((data["A"]["routed"] & ~o["routed"]).sum())
    row["gained"] = int((~data["A"]["routed"] & o["routed"]).sum())
    assert abs((row["gained"] - row["lost"]) / 50 + 93.4 - float(row["routed"])) < 1e-5
    for field in ("cls", "visual", "routed", "flip"):
        for ref in ["A", "S2.29", "S3.08", "I2.29", "I3.08"]:
            delta, lo, hi = interval(o[field], data[ref][field])
            row[f"{field}_vs_{ref}"] = delta
            row[f"{field}_ci_{ref}"] = f"{lo:.3f} to {hi:.3f}"
    row["passes"] = (
        t["loops"] <= 2.5
        and t["saved"] >= 20
        and params <= 0.02 * 30208128
        and row["cls_vs_A"] >= -0.3
        and row["visual_vs_A"] >= -0.5
        and row["flip_vs_A"] >= -2
    )
    rows.append(row)
    print(
        k,
        *[round(float(row[key]), 3) for key in ("routed", "cls", "visual", "flip", "loops", "us", "saved", "gap")],
        row["passes"],
    )
assert len(rows) == 18
write("comparison.csv", rows)

assert len(timings) == 60
old = root.with_name("j-label-free-exits-v1")
prior = torch.load(old / "paired.pt", map_location="cpu", weights_only=True)
control = torch.load(old / "control.pt", map_location="cpu", weights_only=True)
for k in data:
    if k[0] in "AIS":
        baseline = control[k] if k.startswith("S") else prior[k]
        assert torch.equal(data[k]["count"], baseline["count"])
        assert torch.equal(data[k]["routed"], baseline["routed"])
        for key in ("cls", "visual", "flip"):
            assert (data[k][key].float() - baseline[key].float()).abs().mean() < 0.001
