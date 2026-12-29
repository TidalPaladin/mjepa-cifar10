"""Report matched frozen exits and adaptive inference across checkpoints."""

import csv
import json
import math
import statistics
from pathlib import Path

import torch


base = Path(__file__).parent
names = ["reference", "cls", "dense"]
data = {n: torch.load(base / n / "per-image.pt", weights_only=True) for n in names}
rows = []
for n in names:
    summary = json.loads((base / n / "results.json").read_text())
    times = json.loads((base / n / "fixed-times.json").read_text())
    for i, samples in times.items():
        summary["fixed" + i]["us"] = statistics.median(samples)
    for k, row in data[n].items():
        r = dict(model=n, exit_or_budget=k)
        for m in ["cls", "visual", "flip", "gap"]:
            factor = 1 if m == "gap" else 100
            v = row[m].double() * factor
            assert v.shape == (5000,) and torch.isfinite(v).all()
            diff = v - data["reference"][k][m].double() * factor
            margin = 1.96 * diff.std().item() / math.sqrt(len(diff))
            r.update(
                {
                    m: v.mean().item(),
                    m + "_delta": diff.mean().item(),
                    m + "_lo": diff.mean().item() - margin,
                    m + "_hi": diff.mean().item() + margin,
                }
            )
        r.update(
            loops=summary[k].get("loops", k[-1]),
            us=summary[k].get("us", ""),
            saving_pct=100 * (1 - summary[k]["us"] / summary["fixed4" if k.startswith("fixed") else "A"]["us"])
            if "us" in summary[k]
            else "",
        )
        if "loops" in row:
            for i in range(1, 5):
                r["exit" + str(i)] = int((row["loops"] == i).sum())
        rows.append(r)
        print(n, k, *[round(r[t], 3) for t in ["cls", "visual", "flip", "gap"]], r["loops"], round(r["us"] or 0, 1))
    a = [r for r in rows if r["model"] == n]
    early = (a[0]["cls_delta"] + a[1]["cls_delta"]) / 2
    print(
        n,
        "early",
        early,
        "passes",
        early >= 1 and a[3]["cls_delta"] >= -0.5 and a[1]["visual_delta"] >= -1 and a[1]["flip_delta"] >= -2,
    )
with (base / "comparison.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[-1]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
