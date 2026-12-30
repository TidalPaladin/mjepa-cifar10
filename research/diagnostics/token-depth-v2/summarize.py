"""Summarize GPU 2 trials and identify measured latency frontiers."""

import csv
from statistics import median

from schedule import budget, cases, dest, uniform


def write(path, rows):
    with (dest / path).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))


scores = {v["case"]: v for v in read(dest / "results.csv")}
assert set(scores) == set(cases + uniform)
rows = []
frontier = []
for grid in (14, 16, 8):
    n = grid**2
    for batch in (1, 32, 512):
        trials = []
        for trial in (1, 2, 3):
            raw = read(dest / f"timing-{grid}-{batch}-{trial}.csv")
            assert len(raw) == 46 and {r["case"] for r in raw} == set(scores)
            assert all((int(r["grid"]), int(r["batch"]), int(r["trial"])) == (grid, batch, trial) for r in raw)
            trials.append({r["case"]: r for r in raw})

        def times(k):
            return [float(v[k]["median_ms"]) for v in trials]

        current = []
        for k in scores:
            counts = (n, *budget(k, n))
            code = "-".join(map(str, counts))
            assert all(v[k]["counts"] == code for v in trials)
            assert all(0 < b <= a for a, b in zip(counts, counts[1:]))
            qkv = 3 * 384**2
            other = 384**2 + 3 * 384 * 3584 + 2 * (n + 8) * 384
            dense = (n + 8) * (qkv + other)
            macs = 4 * dense + 2 * sum((n + 8) * qkv + (m + 8) * other for m in counts)
            t = times(k)
            ms = median(t)
            assert 0 < min(t) <= max(t) < 10000
            current.append(
                dict(
                    grid=grid,
                    batch=batch,
                    case=k,
                    counts=code,
                    patch_visits=sum(counts) / n,
                    block_compute_pct=100 * macs / (12 * dense),
                    median_ms=ms,
                    min_ms=min(t),
                    max_ms=max(t),
                    images_s=1000 * batch / ms,
                    peak_extra_MiB=median(float(v[k]["increment_MiB"]) for v in trials),
                    vs_U4_saved_pct=100 * (1 - ms / median(times("uniform4"))),
                    vs_U3_saved_pct=100 * (1 - ms / median(times("uniform3"))),
                    **{
                        f"cifar_{name}": float(scores[k][name])
                        for name in ("combined", "visual", "mirror", "loc", "weak_loc", "auroc")
                    },
                )
            )
        for metric in ("combined", "visual", "loc", "mirror"):
            best = -1
            for r in sorted(current, key=lambda v: (v["median_ms"], -v["cifar_" + metric])):
                if r["case"].startswith("R"):
                    continue
                if r["cifar_" + metric] > best:
                    best = r["cifar_" + metric]
                    frontier.append(dict(metric=metric, **r))
        rows.extend(current)
write("latency.csv", rows)
write("frontier.csv", frontier)
for r in rows:
    if r["case"] in ("uniform3", "uniform4", "Ld3r500", "Ld4r500") and r["grid"] != 8:
        print(r["grid"], r["batch"], r["case"], round(r["median_ms"], 3), round(r["vs_U4_saved_pct"], 1))
