"""Compare measured schedules only. No extrapolation from FLOPs to latency."""

import csv
import statistics

from schedule import budget, dest, timed


def read(file):
    with (dest / file).open() as f:
        return list(csv.DictReader(f))


def write(file, rows):
    with (dest / file).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


quality = {r["case"]: r for r in read("quality.csv")}
lower = {(r["case"], r["head"]): float(r["lower"]) for r in read("paired.csv")}
base = float(quality["1234"]["fixed"])
heads = ["fixed", "shared", "specific", "ends", "all", "late"]
rows = []
envelope = []
for g in (14, 16):
    for b in (1, 32, 512):
        trials = []
        for t in (1, 2, 3):
            records = read(f"timing-{g}-{b}-{t}.csv")
            assert len(records) == len(timed) and {r["case"] for r in records} == set(timed)
            assert all(r["counts"] == "-".join(map(str, (g * g, *budget(r["case"], g * g)))) for r in records)
            trials.append({r["case"]: float(r["median_ms"]) for r in records})
        ms = {k: statistics.median(a[k] for a in trials) for k in timed}
        for k in timed:
            rows.append(
                dict(
                    grid=g,
                    batch=b,
                    case=k,
                    counts="-".join(map(str, (g * g, *budget(k, g * g)))),
                    ms=ms[k],
                    min_ms=min(a[k] for a in trials),
                    max_ms=max(a[k] for a in trials),
                    saved_pct=100 * (1 - ms[k] / ms["1234"]),
                    **{h: quality[k][h] for h in heads},
                )
            )
        for h in heads:
            for tol in (0.25, 0.5, 1.0):
                good = [k for k, v in quality.items() if float(v[h]) >= base - tol - 1e-8]
                confident = [k for k in good if lower[k, h] >= -tol - 1e-8]

                def fastest(options):
                    return min((k for k in options if k in ms), key=ms.get, default=None)

                k = fastest(good)
                c = fastest(confident)
                envelope.append(
                    dict(
                        grid=g,
                        batch=b,
                        head=h,
                        tolerance=tol,
                        n=len(good),
                        n_lower_bound=len(confident),
                        fastest=k,
                        accuracy=quality[k][h] if k else None,
                        ms=ms.get(k),
                        saved_pct=100 * (1 - ms[k] / ms["1234"]) if k else None,
                        fastest_lower_bound=c,
                        ms_lower_bound=ms.get(c),
                    )
                )
write("latency.csv", rows)
write("envelope.csv", envelope)
