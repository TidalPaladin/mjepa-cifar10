"""Evaluate the factorized readout from cached predictions. Verify against graph replay separately."""

import csv
from pathlib import Path

import torch
from core import fitpaths, paths
from policy import use_map


d = Path(__file__).resolve().parent
rows = []
for arm in "jg":
    table = {(v["path"], v["method"]): v for v in csv.DictReader((d / f"{arm}-quality.csv").open())}
    sel = torch.load(d / f"{arm}-outcomes.pt", weights_only=True, map_location="cpu")
    for path in paths:
        for key in ("r32", "r64"):
            active = use_map(path)
            m = key if active else "raw"
            p = "pooled" if active else "raw"
            a = table[path, m].copy()
            a.update(method="dual-" + key, pooled=table[path, p]["pooled"], cls=table[path, "raw"]["cls"])
            for i, metric, k in [(0, "pooled", p), (2, "visual", m), (3, "mirror", m), (6, "local", m)]:
                assert abs(float(a[metric]) - 100 * sel[path, k][i].double().mean().item()) < 1e-4
            rows.append(a)
with (d / "dual.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
for arm in "jg":
    for subset in [fitpaths, [p for p in paths if "-" in p and p not in fitpaths]]:
        for key in ("dual-r32", "dual-r64"):
            group = [r for r in rows if r["arm"] == arm and r["method"] == key and r["path"] in subset]
            print(
                arm,
                key,
                len(group),
                [
                    round(sum(float(r[k]) for r in group) / len(group), 3)
                    for k in ["pooled", "visual", "mirror", "local", "weak", "auroc"]
                ],
            )
