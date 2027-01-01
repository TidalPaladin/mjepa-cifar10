import csv
import statistics
from pathlib import Path


d = Path(__file__).resolve().parent
rows = []
for arm in "jg":
    data = list(csv.DictReader((d / f"{arm}-dual-time.csv").open()))
    assert len(data) == 300
    for grid in ["14", "16"]:
        for batch in ["1", "32"]:
            t = [r for r in data if r["grid"] == grid and r["batch"] == batch]

            def ms(p, k):
                v = [float(r["ms"]) for r in t if r["path"] == p and r["method"] == k]
                assert len(v) == 3
                return statistics.median(v)

            for path, key in sorted(set((r["path"], r["method"]) for r in t)):
                x = ms(path, key)
                rows.append(
                    dict(
                        arm=arm,
                        grid=grid,
                        batch=batch,
                        path=path,
                        method=key,
                        ms=round(x, 5),
                        overhead_pct=round((x / ms(path, "raw") - 1) * 100, 3),
                        saving_pct=round((1 - x / ms("1234", "raw")) * 100, 3),
                    )
                )
with (d / "dual_latency.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
for b in ["1", "32"]:
    for k in ["r32", "r64", "age", "strength", "both"]:
        print(b, k, statistics.median(r["overhead_pct"] for r in rows if r["method"] == k and r["batch"] == b))
