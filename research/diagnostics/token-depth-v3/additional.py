import csv
import statistics

from schedule import dest


def read(k):
    with (dest / k).open() as f:
        return list(csv.DictReader(f))


def write(k, rows):
    with (dest / k).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


q = {r["case"]: r for r in read("quality.csv")}
assert len(q) == 53
raw = read("overhead.csv")
assert len(raw) == 252
out = []
for g in ("14", "16"):
    for b in ("1", "32", "512"):
        rows = [v for v in raw if v["grid"] == g and v["batch"] == b]

        def ms(k, m):
            a = [float(v["median_ms"]) for v in rows if v["case"] == k and v["mode"] == m]
            assert len(a) == (1 if b == "512" else 3)
            return statistics.median(a)

        for k in sorted({v["case"] for v in rows}):
            t = ms(k, "raw")
            a = t if k in ("1234", "124") else ms(k, "aligned")
            out.append(
                dict(
                    grid=g,
                    batch=b,
                    case=k,
                    raw_ms=t,
                    aligned_ms=a,
                    added_pct=100 * (a / t - 1),
                    saved_pct=100 * (1 - a / ms("1234", "raw")),
                    fixed=q[k]["fixed"],
                    aligned=q[k]["aligned"],
                    aligned_local=q[k]["aligned_local"],
                )
            )
write("correction_cost.csv", out)
assert len(out) == 60
lower = {(v["case"], v["head"]): float(v["lower"]) for v in read("paired.csv")}
counts = []
for h in ("fixed", "all", "ends", "late", "shared", "specific", "aligned"):
    for tol in (0.25, 0.5, 1.0):
        floor = float(q["1234"]["fixed"]) - tol
        good = [k for k, r in q.items() if float(r[h]) >= floor - 1e-8]
        counts.append(
            dict(
                head=h,
                tolerance=tol,
                passing=len(good),
                lower_bound_passing=sum(lower[k, h] >= -tol - 1e-8 for k in q),
                routed_passing=sum("-" in k for k in good),
                held_out_routed=sum("-" in k and k != "1234-500" for k in good),
            )
        )
write("coverage.csv", counts)
