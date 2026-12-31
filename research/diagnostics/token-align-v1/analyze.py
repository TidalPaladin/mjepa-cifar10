import csv
import statistics
from pathlib import Path

import torch
from core import fitpaths, paths


d = Path(__file__).resolve().parent
groups = {
    "fit": fitpaths,
    "other_dense": ["13", "124"],
    "extra": ["12334", "123334"],
    "sparse": [p for p in paths if "-" in p and p not in fitpaths],
    "full": ["1234"],
}
assert sorted(sum(groups.values(), [])) == sorted(paths)


def write(key, rows):
    with (d / f"{key}.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


rows = []
lat = []
idx = torch.randint(5000, (2000, 5000), generator=torch.Generator().manual_seed(3), dtype=torch.int32)
for arm in "jg":
    scores = list(csv.DictReader((d / f"{arm}-quality.csv").open()))
    vals = torch.load(d / f"{arm}-outcomes.pt", map_location="cpu", weights_only=True)
    methods = list(dict.fromkeys(r["method"] for r in scores))
    assert len(scores) == len(paths) * len(methods) == len(vals)
    for k in methods:
        assert torch.equal(vals["1234", k], vals["1234", "raw"])
    for group, subset in groups.items():

        def mean(k):
            return torch.stack([vals[p, k] for p in subset]).mean(0)

        raw = mean("raw")
        for k in methods:
            obs = mean(k)
            r = dict(arm=arm, group=group, method=k)
            for key in ("pooled", "cls", "visual", "mirror", "margin", "cosine", "local", "weak", "auroc"):
                r[key] = round(
                    statistics.mean(float(v[key]) for v in scores if v["path"] in subset and v["method"] == k), 4
                )
            for i, key in [(0, "pool"), (2, "vis"), (3, "flip"), (6, "loc")]:
                delta = (obs[i] - (mean("pooled") if i == 0 else raw)[i]) * 100
                r[key + "_gain"] = round(delta.mean().item(), 4)
                if group in ("fit", "sparse"):
                    lo, hi = delta[idx].mean(1).quantile(torch.tensor([0.025, 0.975])).tolist()
                    r[key + "_lo"], r[key + "_hi"] = round(lo, 3), round(hi, 3)
                else:
                    r[key + "_lo"] = r[key + "_hi"] = ""
            r["pass_screen"] = (
                r["vis_gain"] >= 1 and min(r["flip_gain"], r["loc_gain"]) >= -1 and r["pool_gain"] >= -0.5
            )
            rows.append(r)
    file = d / f"{arm}-timing.csv"
    if not file.exists():
        continue
    timings = list(csv.DictReader(file.open()))
    if len(timings) != 300:
        continue
    for grid in ["14", "16"]:
        for batch in ["1", "32"]:
            t = [v for v in timings if v["grid"] == grid and v["batch"] == batch]

            def ms(p, k):
                entries = [float(v["ms"]) for v in t if v["path"] == p and v["method"] == k]
                assert len(entries) == 3
                return statistics.median(entries)

            for p, k in sorted(set((v["path"], v["method"]) for v in t)):
                x = ms(p, k)
                lat.append(
                    dict(
                        arm=arm,
                        grid=grid,
                        batch=batch,
                        path=p,
                        method=k,
                        ms=round(x, 5),
                        overhead_pct=round((x / ms(p, "raw") - 1) * 100, 3),
                        saving_pct=round((1 - x / ms("1234", "raw")) * 100, 3),
                    )
                )
write("summary", rows)
if lat:
    write("latency", lat)
