"""Summarize the six configurations at matched horizons and effective depths."""

import csv
import json
import math
import statistics
from pathlib import Path

import numpy as np

from mjepa_cifar10.research.metrics import summarize_convergence
from mjepa_cifar10.research.summary import load_metric_points


base = Path(__file__).parent


def write(name, rows):
    if not rows:
        return
    with (base / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


paths = {
    k: Path(d)
    for k, d in (line.split("=", 1) for line in (base / "tvpaths.sh").read_text().splitlines()[1:])
    if (Path(d) / "terminal.json").is_file()
}
points = {k: load_metric_points(d) for k, d in paths.items()}
horizon = min(p[-1].active_seconds for p in points.values())
params = {"a": 30206592, "i": 16027776, "j": 30208128}
params.update({r["case"]: r["encoder"] for r in map(json.loads, (base / "check.jsonl").open())})
summaries = {}
dense = []
curves = []
timings = []
for k, d in paths.items():
    rows = list(map(json.loads, (d / "metrics.jsonl").open()))
    assert all(math.isfinite(v) for r in rows for v in r.values() if isinstance(v, float))
    a = [r for r in rows if "probe/validation_accuracy" in r]
    assert len(a) == 40 and a[-1]["_step"] == 17400
    s = [r for r in rows if "diagnostics/optimizer_ms" in r and r["_step"] % 50 == 0]
    for r in a:
        curves.append(
            dict(
                case=k,
                epoch=r["probe/validation_epoch"] + 1,
                step=r["_step"],
                minutes=r["convergence/active_seconds"] / 60,
                accuracy=r["probe/validation_accuracy"],
            )
        )
    acc = np.array([r["probe/validation_accuracy"] for r in a])
    sec = a[-1]["convergence/active_seconds"]
    loss = [r["pretrain/loss_jepa"] for r in s]
    grads = [r["pretrain/grad_norm_max"] for r in s]
    q = summarize_convergence(points[k], 0.87685 / 0.95, step_horizon=17400, active_time_horizon=horizon)
    z = dict(
        case=k,
        parameters=params[k],
        peak=max(acc),
        final=acc[-1],
        active_min=sec / 60,
        images_s=sum(r["context/examples"] for r in a) / sec,
        peak_GiB=max(r["context/peak_allocated_bytes"] for r in a) / 2**30,
        optimizer_ms=statistics.median(r["diagnostics/optimizer_ms"] for r in s),
        gradient_p99=np.percentile(grads, 99),
        gradient_max=max(grads),
        spikes=sum(x > 2 * statistics.median(loss[i - 20 : i]) for i, x in enumerate(loss) if i >= 20),
        max_drawdown=max(np.maximum.accumulate(acc) - acc),
        step_auc=q.step_auc,
        time_auc=q.active_time_auc,
        horizon_seconds=horizon,
    )
    for target in [87.685, 90, 92.58]:
        hit = next((r for r in a if r["probe/validation_accuracy"] * 100 >= target), None)
        z[f"minutes_to_{target}"] = hit["convergence/active_seconds"] / 60 if hit else None
        z[f"step_to_{target}"] = hit["_step"] if hit else None
    for case in [k, k + "-ema"]:
        p = base / f"{case}-probe.json"
        if not p.exists():
            continue
        for layer, item in json.loads(p.read_text()).items():
            flat = {f"{name}_{key}": v for name, group in item.items() for key, v in group.items()}
            dense.append(dict(case=case, layer=layer, **flat))
            if layer == "12" and case != k:
                z.update(flat)
    p = base / f"{k}-time.jsonl"
    if p.exists():
        times = list(map(json.loads, p.open()))
        timings.extend(times)
        if times:
            z["us_image"] = times[-1]["us_image"]
    summaries[k] = z
    print(
        k,
        *[
            round(z.get(n, 0), 5)
            for n in (
                "peak",
                "final",
                "active_min",
                "minutes_to_87.685",
                "cls_ridge",
                "visual_ridge",
                "patch_correspondence",
                "patch_gap",
                "us_image",
            )
        ],
    )
write("training", list(summaries.values()))
write("curves", curves)
write("dense", dense)
write("timing", timings)
deltas = []
for left, right in ["tj", "vu", "ua", "va", "ui", "vi", "ta", "ja"]:
    if left in summaries and right in summaries:
        a, b = summaries[left], summaries[right]
        deltas.append(
            dict(
                pair=left + " minus " + right,
                **{
                    k: v - b[k]
                    for k, v in a.items()
                    if isinstance(v, (int, float)) and isinstance(b.get(k), (int, float))
                },
            )
        )
write("deltas", deltas)
