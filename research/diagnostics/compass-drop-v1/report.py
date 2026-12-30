"""Compare fixed-readout predictions with paired validation-image bootstrap intervals."""

import csv
import json
import statistics
from pathlib import Path

import torch


dest = Path(__file__).resolve().parent


def write(name, rows):
    with (dest / name).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


arms = [k for k in "jabcdef" if (dest / f"{k}.pt").exists()]
data = {k: torch.load(dest / f"{k}.pt", map_location="cpu", weights_only=True) for k in arms}
table = {k: {r["path"]: r for r in csv.DictReader((dest / f"{k}.csv").open())} for k in arms}
y = data["a"]["y"]
assert all(torch.equal(v["y"], y) for v in data.values())


def hits(k, path):
    return (data[k]["preds"][path] == y).float() * 100


def early(k):
    return (hits(k, "1") + hits(k, "12")) / 2


def avg(x):
    return round(x.mean().item(), 3)


idx = torch.randint(len(y), (2000, len(y)), generator=torch.Generator().manual_seed(1234), dtype=torch.int32)


def interval(delta):
    q = delta[idx].mean(1).quantile(torch.tensor([0.025, 0.975]))
    return [round(v, 3) for v in q.tolist()]


summary = []
times = []
rows = []
for k in arms:
    t = table[k]
    delta = early(k) - early("a")
    full = hits(k, "1234") - hits("a", "1234")
    lo, hi = interval(delta)
    full_low, full_high = interval(full)
    r = dict(
        arm=k,
        early=avg(early(k)),
        gain=avg(delta),
        lo=lo,
        hi=hi,
        full_gain=avg(full),
        full_lo=full_low,
        full_hi=full_high,
        passes=avg(delta) >= 1 and avg(full) >= -0.5,
    )
    for p in ("1", "12", "123", "1234", "13", "14", "124", "12334", "123334", "1234-750", "1234-500"):
        r[p] = avg(hits(k, p))
    for tol in (0.25, 0.5, 1):
        accepted = [p for p in t if float(t[p]["fixed"]) >= avg(hits("a", "1234")) - tol]
        r[f"within_{tol}"] = len(accepted)
        r[f"min_loops_{tol}"] = min((int(t[p]["visits"]) for p in accepted), default=None)
    summary.append(r)
    for p, v in t.items():
        rows.append(dict(**v, delta_A=avg(hits(k, p) - hits("a", p)), delta_own_full=avg(hits(k, p) - hits(k, "1234"))))
    if k == "j":
        continue
    d = (
        Path("logs/research")
        / ("compass-drop-v1-mixed" if k in "ef" else "compass-drop-v1")
        / "runs"
        / f"pretrain-{k}-seed0"
    )
    metrics = list(map(json.loads, (d / "metrics.jsonl").read_text().splitlines()))
    val = [m for m in metrics if "probe/validation_accuracy" in m]
    assert len(val) == 50 and val[-1]["_step"] == 2175
    last = val[-1]
    elapsed = last["convergence/active_seconds"]
    seconds = (elapsed - val[1]["convergence/active_seconds"]) / 48
    times.append(
        dict(
            arm=k,
            online=round(last["probe/validation_accuracy"] * 100, 3),
            peak=round(max(v["probe/validation_accuracy"] for v in val) * 100, 3),
            seconds=round(elapsed, 2),
            steady_epoch=round(seconds, 3),
            images_sec=round(44544 / seconds, 1),
            peak_gib=round(max(v["context/peak_allocated_bytes"] for v in val) / 2**30, 3),
            last_block_visits=last["context/mean_iterations"],
            max_grad=max(m["pretrain/grad_norm_max"] for m in metrics if "pretrain/grad_norm_max" in m),
            optimizer_ms=statistics.median(
                m["diagnostics/optimizer_ms"] for m in metrics if "diagnostics/optimizer_ms" in m
            ),
            sha=data[k]["sha"],
        )
    )
write("comparison.csv", summary)
write("quality.csv", rows)
write("training.csv", times)
