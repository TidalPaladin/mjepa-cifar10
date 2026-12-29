import csv
import json
import math
import statistics

import torch
from maps import old, out


def get(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def delta(a, b):
    x = (a - b).double()
    m = x.mean().item()
    e = 1.96 * x.std().item() / math.sqrt(len(x))
    return [round(v, 4) for v in (m, m - e, m + e)]


data = get(out / "paired.pt")
counts = get(old / "counts.pt")
weights = get(out / "weights.pt")
times = json.loads((out / "times.json").read_text())
assert len(times) == 30 and all(len(v) == 3 for v in times.values())
params = json.loads((old / "params.json").read_text())
rows = []
for (key, k), v in data.items():
    hit = v["accuracy"]
    assert hit.shape == (5000,) and torch.isfinite(hit).all()
    size = sum(t.numel() for row in weights.get(k, []) for t in row)
    row = dict(
        budget=key,
        method=k,
        accuracy=round(hit.double().mean().item(), 4),
        unchanged=round(v["unchanged"].double().mean().item(), 4) if "unchanged" in v else "",
        loops=round(counts[key].double().mean().item(), 4) if key in counts else int(key[-1]),
        projection_coefficients=size,
        percent_with_I_and_patches=round(100 * (size + params["L"] + params["gate"]) / params["encoder"], 3),
    )
    for ref, refkey, refmethod in [
        ("concat", key, "concat"),
        ("supervised", "S" + key[1:] if key.startswith("I") else key, k),
        ("S_concat", "S" + key[1:] if key.startswith("I") else key, "concat"),
    ]:
        if ref != "concat" and not key.startswith("I"):
            continue
        for label, value in zip(["diff", "lo", "hi"], delta(hit, data[refkey, refmethod]["accuracy"]), strict=True):
            row[ref + "_" + label] = value
    tag = "A" if key == "F4" else key
    if tag + "-" + k in times:
        latency = statistics.median(times[tag + "-" + k])
        row["us"] = round(latency, 3)
        row["vs_concat_pct"] = round((latency / statistics.median(times[tag + "-concat"]) - 1) * 100, 3)
        row["saving_pct"] = round((1 - latency / statistics.median(times["A-" + k])) * 100, 3)
    rows.append(row)
    if key == "I2.29":
        print(
            k,
            row["accuracy"],
            row["unchanged"],
            row["concat_diff"],
            row["concat_lo"],
            row["concat_hi"],
            row["us"],
            row["percent_with_I_and_patches"],
        )
with (out / "results.csv").open("w") as f:
    writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
