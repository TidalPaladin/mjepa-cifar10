"""Paired evaluation, equal weight per path within each checkpoint and grid."""

import csv
import statistics

import torch
from age import cal, dest, methods, previous, sparse
from core import paths


groups = dict(
    unseen=sparse,
    trained=[p for p in cal if "-" in p],
    early=["1", "12"],
    three=["123"],
    extra=["12334", "123334"],
    full=["1234"],
    alternate=["13", "124"],
)
assert sorted(sum(groups.values(), [])) == sorted(paths)


def write(name, rows):
    with (dest / name).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def table(p):
    return {(r["path"], r["method"]): r for r in csv.DictReader(p.open())}


def read(p):
    return torch.load(p, map_location="cpu", weights_only=True)


summary = []
paired = []
for arm in "jg":
    for grid in ["cifar", 14, 16]:
        data = table(dest / f"{arm}-{grid}.csv")
        assert len(data) == 102
        if grid == "cifar":
            ref = table(previous / f"{arm}-quality.csv")
            for path in paths:
                for key in ("raw", "r32", "r64"):
                    control = "raw" if "-" not in path and len(path) >= 3 else key
                    for field in ("visual", "mirror", "local", "weak", "auroc"):
                        assert abs(float(data[path, key][field]) - float(ref[path, control][field])) < 0.011
            scores = read(dest / f"{arm}-outcomes.pt")
            metrics = {"visual": 2, "mirror": 3, "local": 6}
        else:
            scores = read(dest / f"{arm}-{grid}-outcomes.pt")["results"]
            metrics = {"iou": 0, "point": 2, "mirror": 3, "spot": 7}
        for path in ["1234", "12334", "123334"]:
            for key in methods:
                assert torch.equal(scores[path, key], scores[path, "raw"])
        for group, subset in groups.items():
            for key in methods:
                r = dict(arm=arm, grid=grid, group=group, method=key)
                for field in (
                    "pooled",
                    "visual",
                    "iou",
                    "micro_iou",
                    "point",
                    "perm_iou",
                    "perm_point",
                    "mirror",
                    "margin",
                    "local",
                    "spot",
                    "weak",
                    "auroc",
                    "weak_auc",
                    "tpr5",
                    "weak_tpr5",
                ):
                    r[field] = (
                        round(statistics.mean(float(data[p, key][field]) for p in subset), 5)
                        if field in data[subset[0], key]
                        else ""
                    )
                summary.append(r)

        def get(key):
            v = torch.stack([scores[p, key] for p in sparse])
            if grid != "cifar":
                v[:, 0] = v[:, 0] / v[:, 1].clamp_min(1)
            return v.mean(0)

        ref = get("r32")
        n = ref.size(1)
        idx = torch.randint(n, (2000, n), generator=torch.Generator().manual_seed(33), dtype=torch.int32)
        for key in ["age", "strength", "both", "r64"]:
            change = (get(key) - ref) * 100
            for metric, i in metrics.items():
                lo, hi = change[i][idx].mean(1).quantile(torch.tensor([0.025, 0.975])).tolist()
                paired.append(
                    dict(
                        arm=arm,
                        grid=grid,
                        method=key,
                        metric=metric,
                        gain=round(change[i].mean().item(), 4),
                        lo=round(lo, 4),
                        hi=round(hi, 4),
                    )
                )
write("summary.csv", summary)
write("paired.csv", paired)
