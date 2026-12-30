"""Rebuild matched screen results from verified terminal runs and validation predictions."""

import csv
import json
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parent


def load(p):
    return torch.load(p, map_location="cpu", weights_only=True)


def read(p):
    return json.loads(p.read_text())


def write(name, rows):
    with (ROOT / name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def rank(p, b):
    b = b.sort().values
    return (torch.searchsorted(b, p) + torch.searchsorted(b, p, right=True)).double() / (2 * len(b))


def signals(k, i):
    d = ROOT / k
    feat = load(d / "probe.pt")
    hit, loc, p, b, t = load(d / "effects.pt")["H0", f"F{i + 1}"]
    cls, mean, avg = feat["hits"][:, i]
    return dict(
        online=feat["online"][i],
        cls=cls,
        visual=mean,
        combined=avg,
        mirror=feat["mirror"][i, 0],
        auc=1 + rank(p, b) - rank(b, p),
        sensitivity=hit,
        specificity=b <= t,
        localization=loc,
        response=load(d / "head.pt")["response"][i],
    )


def score(v, metric):
    return v.double().mean().item() * (50 if metric == "auc" else 100)


def pair(k, n, ref, v, base):
    for name, a in v.items():
        delta = a.double() - base[name].double()
        mid = score(delta, name)
        half = 196 * delta.std().item() / len(delta) ** 0.5
        intervals.append(
            dict(case=k, depth=n, reference=ref, metric=name, delta=mid, lower=mid - half, upper=mid + half)
        )


stats = []
curves = []
exits = []
intervals = []
groups = []
for k in ["r0", "r2", "r3", "r4"]:
    d = ROOT / k
    if not (d / "done.json").exists():
        continue
    info = read(d / "done.json")
    run = Path(info["run"])
    restore = read(run / "restore-check.json")
    assert not restore["gram_bytes"]
    records = [json.loads(x) for x in (run / "metrics.jsonl").read_text().splitlines()]
    val = [x for x in records if "probe/validation_accuracy" in x]
    assert len(val) == (20 if k.startswith("p") else 50)
    assert val[-1]["convergence/lifetime_step"] == 17400 + restore["steps"]
    assert all(np.isfinite(v) for r in records for v in r.values() if isinstance(v, float))
    acc = np.array([x["probe/validation_accuracy"] * 100 for x in val])
    steps = np.array([x["_step"] for x in val])
    sec = np.array([x["convergence/active_seconds"] for x in val])
    for x, y, z in zip(steps, sec, acc, strict=True):
        curves.append(dict(case=k, step=x, active_seconds=y, accuracy=z))
    grad = [r["pretrain/grad_norm_max"] for r in records if "pretrain/grad_norm_max" in r]
    stats.append(
        dict(
            case=k,
            wandb=read(run / "terminal.json")["wandb_run_id"],
            sha=info["sha"],
            peak=acc.max(),
            final=acc[-1],
            drawdown=max(np.maximum.accumulate(np.r_[92.56, acc])[1:] - acc),
            recovery_min=next((t / 60 for t, a in zip(sec, acc) if a >= 92.56 - 1e-5), "censored"),
            minutes=sec[-1] / 60,
            images_s=sum(x["context/examples"] for x in val) / sec[-1],
            max_grad=max(grad),
            peak_MiB=max(x["context/peak_allocated_bytes"] for x in val) / 2**20,
            optimizer_MiB=restore["optimizer_bytes"] / 2**20,
            step_avg=np.trapezoid(acc, steps) / (steps[-1] - steps[0]),
        )
    )
    baseline = k[0] + "0"
    for i in range(info["budgets"]):
        n = 12 + 4 * i
        series = signals(k, i)
        pair(k, n, baseline, series, signals(baseline, 0))
        if i:
            pair(k, n, k + "-12", series, signals(k, 0))
        if i and k in ("r2", "r4"):
            pair(k, n, "r3-16", series, signals("r3", 1))
        if i == 2:
            pair(k, n, k + "-16", series, signals(k, 1))
        feat = load(d / "probe.pt")
        _, _, p, b, _ = load(d / "effects.pt")["H0", f"F{i + 1}"]
        measures = {name: score(v, name) for name, v in series.items()}
        for s in (95, 99):
            t = b.kthvalue(len(b) * s // 100).values
            measures[f"sens{s}"] = score(p > t, "sens")
            measures[f"spec{s}"] = score(b <= t, "spec")
        exits.append(dict(case=k, depth=n, **measures, **feat["geometry"][i]))
        for row in csv.DictReader((d / "signals.csv").open()):
            if row["head"] == "H0" and row["route"] == f"F{i + 1}":
                groups.append(
                    dict(case=k, depth=n, **{j: v for j, v in row.items() if j not in ("route", "loops", "head")})
                )
                if row["group"] == "all":
                    assert abs(float(row["auroc"]) - measures["auc"]) < 0.001
for phase in "pr":
    part = [r for r in stats if r["case"][0] == phase]
    if not part:
        continue
    series = {
        r["case"]: np.array([(v["active_seconds"], v["accuracy"]) for v in curves if v["case"] == r["case"]]).T
        for r in part
    }
    start = max(t[0] for t, a in series.values())
    end = min(t[-1] for t, a in series.values())
    for r in part:
        t, a = series[r["case"]]
        times = np.r_[start, t[(t > start) & (t < end)], end]
        r.update(time_avg=np.trapezoid(np.interp(times, t, a), times) / (end - start), start_sec=start, end_sec=end)
write("training.csv", stats)
write("curves.csv", curves)
write("exits.csv", exits)
write("paired.csv", intervals)
write("strata.csv", groups)
for r in exits:
    print(
        r["case"],
        r["depth"],
        *[round(r[j], 2) for j in ("online", "combined", "visual", "mirror", "auc", "sens95", "localization")],
    )

matched = []
control = [r for r in curves if r["case"] == "r0"]
for row in stats:
    values = [r for r in curves if r["case"] == row["case"]]
    limit = min(values[-1]["active_seconds"], control[-1]["active_seconds"])

    def interp(rows):
        return np.interp(limit, [v["active_seconds"] for v in rows], [v["accuracy"] for v in rows])

    matched.append(
        dict(
            case=row["case"],
            minutes=limit / 60,
            accuracy=interp(values),
            control=interp(control),
            epoch=np.interp(limit, [v["active_seconds"] for v in values], np.arange(1, len(values) + 1)),
        )
    )
write("matched.csv", matched)
