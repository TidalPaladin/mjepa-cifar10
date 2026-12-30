"""Compare all available final checkpoints with J using paired validation sources."""

import csv
import json
from pathlib import Path

import numpy as np
import torch


d = Path("/mnt/data/compass-gram-v1")


def load(p):
    return torch.load(p, map_location="cpu", weights_only=True)


def save(name, items):
    with (d / name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(items[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(items)


def placements(p, b):
    def rank(a, v):
        v = v.sort().values
        return (torch.searchsorted(v, a) + torch.searchsorted(v, a, right=True)).double() / (2 * len(v))

    return rank(p, b) + 1 - rank(b, p)


def features(k):
    path = d / k
    x = load(path / "frozen.pt")
    measures = load(path / "effects.pt")
    z = {}
    for e in range(4):
        hit, loc, p, b, t = measures["H0", f"F{e + 1}"]
        z[e] = dict(
            cls=x["correct"][0, e],
            visual=x["correct"][1, e],
            avg=x["correct"][2, e],
            mirror=x["flip"][e, 0],
            response=x["response"][e],
            sens=hit,
            spec=b <= t,
            loc=loc,
            auc=placements(p, b),
        )
    return z


def get_run(n):
    if n == "J":
        return Path("logs/research/compass-loop-v3/runs/pretrain-j-norms-seed0")
    return next(
        p.parent
        for p in Path("logs/research").glob("compass-gram-v1*/runs/pretrain-" + n.lower() + "-*-seed0/terminal.json")
        if "smoke" not in str(p)
    )


def training(n):
    root = get_run(n)
    a = [json.loads(v) for v in (root / "metrics.jsonl").read_text().splitlines()]
    v = [x for x in a if "probe/validation_accuracy" in x]
    assert len(v) == 40 and v[-1]["_step"] == 17400
    c = "convergence/active_seconds"
    y = "probe/validation_accuracy"
    gn = np.array([x["pretrain/grad_norm_max"] for x in a if "pretrain/grad_norm_max" in x])
    row = dict(
        model=n,
        peak=100 * max(x[y] for x in v),
        final=100 * v[-1][y],
        active_min=v[-1][c] / 60,
        peak_MiB=max(x["context/peak_allocated_bytes"] for x in v) / 2**20,
        images_s=sum(x["context/examples"] for x in v) / v[-1][c],
        p99_grad=np.quantile(gn, 0.99),
        max_grad=max(gn),
        drawdown_pp=max(max(t[y] for t in v[: i + 1]) - x[y] for i, x in enumerate(v)) * 100,
    )
    for goal in (0.8406, 0.87685, 0.8873):
        r = next((x for x in v if x[y] >= goal - 1e-7), {})
        row[f"min_{goal}"] = r[c] / 60 if r else ""
        row[f"step_{goal}"] = r.get("_step", "")
    return row, [dict(model=n, step=x["_step"], min=x[c] / 60, accuracy=100 * x[y]) for x in v]


baseline = features("J")
stats = []
curves = []
summary = []
intervals = []
signals = []
for k in ("J", "AB", "AC", "AD", "AE", "AF", "AG", "AH"):
    if not (d / k / "summary.json").exists():
        continue
    row, vals = training(k)
    stats.append(row)
    curves += vals
    paths = list(csv.DictReader((d / k / "signals.csv").open()))
    signals.extend(dict(model=k, **r) for r in paths if r["head"] == "H0")
    for e, series in features(k).items():
        result = dict(model=k, exit=e + 1)
        for metric, v in series.items():
            w = v.double() * 100
            delta = w - baseline[e][metric].double() * 100
            av = w.mean().item()
            diff = delta.mean().item()
            if metric == "auc":
                av /= 2
                diff /= 2
            half = 1.96 * delta.std().item() / len(delta) ** 0.5
            result[metric] = av
            intervals.append(
                dict(model=k, exit=e + 1, metric=metric, value=av, delta=diff, lower=diff - half, upper=diff + half)
            )
        assert (
            abs(
                result["auc"]
                - float(
                    next(
                        r["auroc"]
                        for r in paths
                        if r["head"] == "H0" and r["route"] == f"F{e + 1}" and r["group"] == "all"
                    )
                )
            )
            < 0.001
        )
        summary.append(result)
    print(k, {name: round(v, 2) for name, v in result.items() if name != "model"})
save("training.csv", stats)
save("curves.csv", curves)
save("frozen.csv", summary)
save("paired.csv", intervals)
save("signals.csv", signals)

# Common observed window, without extrapolating to initialization or beyond the fastest run.
start = max(r["min"] for r in curves if r["step"] == 435)
end = min(r["active_min"] for r in stats)
efficiency = []
matched = []
for row in stats:
    k = row["model"]
    window = [r for r in curves if r["model"] == k]
    minutes = np.array([r["min"] for r in window])
    accuracy = np.array([r["accuracy"] for r in window])
    times = np.r_[start, minutes[(minutes > start) & (minutes < end)], end]
    efficiency.append(
        dict(
            model=k,
            first_min=start,
            last_min=end,
            step_mean_pct=np.trapezoid(accuracy) / (len(window) - 1),
            time_mean_pct=np.trapezoid(np.interp(times, minutes, accuracy), times) / (end - start),
            last_half_min=minutes[-1] - minutes[19],
        )
    )
    effects = load(d / k / "effects.pt")
    for e in range(1, 5):
        _, _, p, b, _ = effects["H0", f"F{e}"]
        for spec in (95, 99):
            threshold = b.kthvalue(len(b) * spec // 100).values
            matched.append(
                dict(
                    model=k,
                    exit=e,
                    requested_spec=spec,
                    observed_spec=(b <= threshold).double().mean().item() * 100,
                    sensitivity=(p > threshold).double().mean().item() * 100,
                )
            )
save("efficiency.csv", efficiency)
save("roc_points.csv", matched)

# Keep subgroup masks independent of all predictions. Only these indicators are needed for reanalysis.
subsets = d / "subsets.pt"
if not subsets.exists():
    info = load(Path("/mnt/data/deploy-v1/val.pt"))[1]
    torch.save(
        {
            "weak": (info["width"] <= 2) & (info["band"] == 0),
            "strong": (info["width"] >= 4) & (info["band"] == 2),
            "boundary0": info["boundary"] == 0,
            "boundary1": info["boundary"] == 1,
        },
        subsets,
    )
strata = []
for name, sel in load(subsets).items():
    for row in stats:
        k = row["model"]
        hit, loc, p, b, t = load(d / k / "effects.pt")["H0", "F4"]
        for metric, values in {"auc": placements(p[sel], b[sel]), "loc": loc[sel], "sens": hit[sel]}.items():
            vals = values.double() * 100
            if k == "J":
                if metric == "auc":
                    ref = {}
                ref[metric] = vals
            diff = vals - ref[metric]
            half = 1.96 * diff.std().item() / len(diff) ** 0.5
            scale = 2 if metric == "auc" else 1
            delta = diff.mean().item() / scale
            strata.append(
                dict(
                    model=k,
                    group=name,
                    n=len(vals),
                    metric=metric,
                    value=vals.mean().item() / scale,
                    delta=delta,
                    lower=delta - half,
                    upper=delta + half,
                )
            )
save("strata.csv", strata)
