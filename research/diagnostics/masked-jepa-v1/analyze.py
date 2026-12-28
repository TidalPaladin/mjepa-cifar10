import csv
import json
import math
import statistics
from pathlib import Path

from mjepa_cifar10.research.metrics import summarize_convergence
from mjepa_cifar10.research.summary import load_metric_points


base = Path(__file__).parent
root = Path("logs/research")
paths = {
    d.name[9]: d
    for s in ["masked-jepa-v1", "masked-jepa-v1-pair"]
    for d in (root / s / "runs").glob("pretrain-*")
    if (d / "terminal.json").exists() and json.loads((d / "terminal.json").read_text())["exit_code"] == 0
}
points = {k: load_metric_points(d) for k, d in paths.items()}
peak = max(p.accuracy for p in points["a"])
horizon = min(p[-1].active_seconds for p in points.values())


def write(name, rows):
    with (base / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


curves = []
summary = []
dense = []
diagnostics = []
for k, d in sorted(paths.items()):
    rows = list(map(json.loads, (d / "metrics.jsonl").open()))
    assert all(math.isfinite(v) for r in rows for v in r.values() if isinstance(v, float))
    a = [r for r in rows if "probe/validation_accuracy" in r]
    b = [r for r in rows if "diagnostics/optimizer_ms" in r]
    for r in a:
        curves.append(dict(case=k, **r))
    for r in b:
        diagnostics.append(dict(case=k, **r))
    assert len(a) == 4 and a[-1]["_step"] == 1740
    metrics = summarize_convergence(points[k], peak, step_horizon=1740, active_time_horizon=horizon).to_dict()
    sec = points[k][-1].active_seconds
    loss = [r["pretrain/loss_jepa"] for r in b]
    res = dict(
        case=k,
        **metrics,
        minutes=sec / 60,
        images_s=sum(r["context/examples"] for r in a) / sec,
        peak_GiB=max(r["context/peak_allocated_bytes"] for r in a) / 2**30,
        optimizer_ms=statistics.median(r["diagnostics/optimizer_ms"] for r in b),
        grad_max=max(r["pretrain/grad_norm_max"] for r in b),
        loss_spikes=sum(v > 2 * statistics.median(loss[i - 20 : i]) for i, v in enumerate(loss) if i >= 20),
        **json.loads((d / "restore-check.json").read_text()),
    )
    for case in [k, "a-ema"] if k == "a" else [k]:
        p = base / f"{case}-probe.json"
        if not p.exists():
            continue
        for layer, item in json.loads(p.read_text()).items():
            flat = {f"{name}_{key}": v for name, group in item.items() for key, v in group.items()}
            dense.append(dict(case=case, layer=layer, **flat))
            if layer == "12" and case == k:
                res.update(flat)
    summary.append(res)
write("curves", curves)
write("training", diagnostics)
if dense:
    write("dense", dense)
ref = summary[0]
for r in summary:
    if "cls_ridge" in r:
        gates = dict(
            cls=r["cls_ridge"] >= ref["cls_ridge"] - 0.02
            or (r["step_auc"] >= ref["step_auc"] and r["minutes"] <= 0.8 * ref["minutes"]),
            visual=r["visual_ridge"] >= ref["visual_ridge"] - 0.02,
            centroid=r["visual_centroid"] >= ref["visual_centroid"] - 0.03,
            correspondence=r["patch_correspondence"] >= ref["patch_correspondence"] - 0.05,
            gap=r["patch_gap"] >= 0.8 * ref["patch_gap"],
            time=r["active_time_auc"] >= ref["active_time_auc"] - 0.02,
            geometry=r["patch_cosine"] < 0.99 and r["patch_energy"] > 0.01 and r["cls_variance"] > 0,
        )
        r["missed"] = ",".join(k for k, v in gates.items() if not v)
    print(
        r["case"],
        *[
            round(r.get(k, 0) * 100, 2)
            for k in (
                "final_accuracy",
                "step_auc",
                "active_time_auc",
                "cls_ridge",
                "visual_ridge",
                "visual_centroid",
                "patch_correspondence",
                "patch_gap",
                "patch_cosine",
            )
        ],
        round(r["minutes"], 2),
        round(r["peak_GiB"], 2),
        r.get("missed", ""),
    )
write("summary", summary)
write(
    "deltas",
    [
        dict(
            case=r["case"],
            **{
                k: v - ref[k]
                for k, v in r.items()
                if isinstance(v, (float, int)) and isinstance(ref.get(k), (float, int))
            },
        )
        for r in summary
    ],
)
