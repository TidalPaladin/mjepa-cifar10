"""Paired fixed, mixed and label-free comparisons at predefined natural exits."""

import csv
import hashlib
import json
from pathlib import Path

import torch


dest = Path(__file__).resolve().parent
arms = [k for k in "aefgjh" if (dest / f"{k}.pt").exists()]


def write(name, rows):
    with (dest / name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


data = {k: torch.load(dest / f"{k}.pt", map_location="cpu", weights_only=True) for k in arms}
y = data["a"]["y"]
assert len(y) == 5000 and all(torch.equal(a["y"], y) for a in data.values())
quality = [r for k in arms for r in csv.DictReader((dest / f"{k}.csv").open())]
previous = Path("research/diagnostics/compass-drop-v1")
for row in csv.DictReader((previous / "quality.csv").open()):
    k = row["arm"]
    if k not in "aefj" or k not in arms:
        continue
    current = next(r for r in quality if r["path"] == row["path"] and r["arm"] == k)
    assert abs(float(current["fixed"]) - float(row["fixed"])) <= 0.05
for row in csv.DictReader((previous / "readouts.csv").open()):
    k = row["arm"]
    if k not in arms or k not in "aef" or row["readout"] != "all":
        continue
    for i, p in enumerate(["1", "12", "123", "1234"], 1):
        current = next(r for r in quality if r["path"] == p and r["arm"] == k)
        assert abs(float(current["mixed"]) - float(row[str(i)])) <= 0.05
write("quality.csv", quality)
idx = torch.randint(len(y), (2000, len(y)), generator=torch.Generator().manual_seed(137), dtype=torch.int32)


def hits(k, m, p):
    return (data[k][m][p] == y).float() * 100


def early(k, m):
    return (hits(k, m, "1") + hits(k, m, "12")) / 2


def stats(d):
    lo, hi = d[idx].mean(1).quantile(torch.tensor([0.025, 0.975])).tolist()
    return [round(i, 3) for i in (d.mean().item(), lo, hi)]


rows = []
for k, control in [("g", "a"), ("g", "e"), ("g", "f"), ("h", "j")]:
    if k not in arms or control not in arms:
        continue
    for m in ["preds", "mixed", "aligned"]:
        for measure, x in [
            ("early", early(k, m) - early(control, m)),
            ("full", hits(k, m, "1234") - hits(control, m, "1234")),
            ("alignment_vs_fixed", early(k, "aligned") - early(k, "preds")),
        ]:
            if measure.startswith("alignment") and m != "aligned":
                continue
            v, lo, hi = stats(x)
            rows.append(dict(arm=k, reference=control, head=m, measure=measure, delta=v, low=lo, high=hi))
write("paired.csv", rows)
times = []
for k in arms:
    study = {
        "a": "compass-drop-v1",
        "e": "compass-drop-v1-mixed",
        "f": "compass-drop-v1-mixed",
        "g": "compass-drop-v2",
        "j": "compass-loop-v3",
        "h": "compass-drop-v2-scratch",
    }[k]
    run = "j-norms" if k == "j" else k
    d = Path("logs/research") / study / "runs" / f"pretrain-{run}-seed0"
    with (d / "checkpoint.pt").open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == data[k]["sha"]
    vals = [
        v for v in map(json.loads, (d / "metrics.jsonl").read_text().splitlines()) if "probe/validation_accuracy" in v
    ]
    last = vals[-1]
    assert last["_step"] == (17400 if k in "jh" else 2175)
    times.append(
        dict(
            arm=k,
            step=last["_step"],
            final=round(last["probe/validation_accuracy"] * 100, 2),
            peak=round(max(v["probe/validation_accuracy"] for v in vals) * 100, 2),
            seconds=round(last["convergence/active_seconds"], 2),
            peak_gib=round(max(v["context/peak_allocated_bytes"] for v in vals) / 2**30, 3),
            target_seconds=next(
                (round(v["convergence/active_seconds"], 2) for v in vals if v["probe/validation_accuracy"] >= 0.87685),
                None,
            ),
            sha=data[k]["sha"],
        )
    )
write("training.csv", times)
