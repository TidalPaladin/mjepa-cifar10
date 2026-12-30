"""Aggregate three randomized-order trials by median batch latency."""

import csv
from pathlib import Path
from statistics import median


root = Path("/mnt/data/token-depth-v1")
rows = []
for i in range(1, 4):
    with (root / f"latency-{i}.csv").open() as f:
        data = list(csv.DictReader(f))
        assert len(data) == 45 and len({(r["case"], r["batch"]) for r in data}) == 45
        rows.extend(data)
with (root / "latency.csv").open("w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["case", "batch", "median_ms", "replay_ms", "vs_full_pct_saved", "vs_three_pct_saved"])
    for b in ["1", "32", "512"]:

        def measure(k, col="replay_ms"):
            times = [float(r[col]) for r in rows if r["case"] == k and r["batch"] == b]
            assert len(times) == 3
            return median(times)

        for case in sorted({r["case"] for r in rows}):
            t = measure(case)
            w.writerow(
                [
                    case,
                    b,
                    measure(case, "median_ms"),
                    t,
                    100 * (1 - t / measure("uniform4")),
                    100 * (1 - t / measure("uniform3")),
                ]
            )
