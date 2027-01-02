"""Compare archived and prefix trials at their actual validation steps."""

import csv
import json
import statistics
from pathlib import Path


root = Path(__file__).resolve().parent
dirs = {
    "A": "../../cifar-rotary-study/mjepa-cifar10/logs/research/compass-init-v1/runs/pretrain-d-orthogonal-seed0",
    "D": "logs/research/compass-loop-v1/runs/pretrain-d-fixed-seed0",
    "J": "logs/research/compass-loop-v3/runs/pretrain-j-norms-seed0",
    "R": "../../cifar-moe-study/mjepa-cifar10/logs/research/compass-moe-v1/runs/pretrain-r-learned-seed0",
}
dirs = {k: dirs[k] for k in ["D", "J", "R"]}
dirs["M3"] = "logs/research/prefix-moe-v1/runs/pretrain-m3-seed0"
dirs.update({k: f"logs/research/moe-routing-v2/runs/pretrain-{k.lower()}-seed0" for k in ("CHOICE", "REUSE")})
params = dict(D=15999360, J=30208128, R=30186624, M3=42618624, CHOICE=42618624, REUSE=30186624)


def write(name, rows):
    if not rows:
        return
    with (root / name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


curves = []
result = []
routes = []
for k, p in dirs.items():
    path = Path(p) / "metrics.jsonl"
    if not path.exists():
        continue
    rows = list(map(json.loads, path.read_text().splitlines()))
    val = [m for m in rows if "probe/validation_accuracy" in m]
    if not val:
        continue

    def get(key):
        return [m[key] for m in rows if key in m]

    acc = [m["probe/validation_accuracy"] * 100 for m in val]
    times = [m["convergence/active_seconds"] / 60 for m in val]
    for m, a, t in zip(val, acc, times, strict=True):
        curves.append(dict(arm=k, step=m["_step"], accuracy=a, minutes=t))
    best = 0
    draw = 0
    for a in acc:
        best = max(a, best)
        draw = max(draw, best - a)
    grad = get("pretrain/grad_norm_max")
    rec = dict(
        arm=k,
        params=params[k],
        step=val[-1]["_step"],
        peak=max(acc),
        final=acc[-1],
        minutes=times[-1],
        target=next((t for t, a in zip(times, acc) if a >= 87.685), None),
        img_s=val[-1]["_step"] * 1024 / (60 * times[-1]),
        GiB=max(get("context/peak_allocated_bytes")) / 2**30,
        optimizer_ms=statistics.median(get("diagnostics/optimizer_ms")),
        drawdown=draw,
        grad_max=max(grad),
        grad_p99=statistics.quantiles(grad, n=100, method="inclusive")[-1],
    )
    result.append(rec)
    for tag in ["core0/", "core1/"] if k == "REUSE" else [""] if k in ("M3", "CHOICE") else []:
        rr = [r for r in rows if tag + "routing/balance" in r]
        for i in range(sum(x.startswith(tag + "routing/load_") for x in rr[0])):
            loads = [r[tag + f"routing/load_{i}"] for r in rr]
            norms = [r[tag + f"routing/grad_{i}"] for r in rr]
            routes.append(
                dict(
                    arm=k,
                    bank=tag,
                    expert=i,
                    samples=len(rr),
                    mean=statistics.mean(loads),
                    minimum=min(loads),
                    last50=statistics.mean(loads[-50:]),
                    median_grad=statistics.median(norms),
                    nonzero_gradient_samples=sum(x > 0 for x in norms),
                )
            )
    print(k, *[round(v, 3) if isinstance(v, float) else v for v in list(rec.values())[2:10]])
write("summary.csv", result)
write("curves.csv", curves)
write("expert_load.csv", routes)
