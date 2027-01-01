import csv
import json
from pathlib import Path


base = Path(__file__).parent


def read(name):
    return list(csv.DictReader((base / name).open()))


table = []
latency = []
routes = []
diffs = []
for arm in ("d", "m1", "j", "m3", "m4", "m6"):
    if not (base / (arm + ".csv")).exists():
        continue
    r = {row["path"]: row for row in read(arm + ".csv")}
    table.append(
        [arm]
        + [
            float(r[p][key])
            for p, key in [
                ("1234", "fixed"),
                ("1234", "visual"),
                ("1234", "mirror"),
                ("1", "specific"),
                ("12", "specific"),
                ("123", "specific"),
                ("1234-500", "fixed"),
                ("1234-500", "mirror"),
            ]
        ]
    )
    if (base / (arm + "-latency.csv")).exists():
        t = read(arm + "-latency.csv")
        latency.append([arm] + [float(row["ms"]) for row in t if row["method"] != "split" and row["visits"] == "4"])
    if arm.startswith("m"):
        data = json.loads((base / (arm + "-routes.json")).read_text())
        routes.append(
            [arm] + [100 * data[k] for k in ("teacher_student", "masked", "mirror", "unrelated_mirror", "photometric")]
        )
for rows in (table, latency, routes):
    for a, *vals in rows:
        print("|", a.upper(), "|", " | ".join(f"{v:.2f}" for v in vals), "|")
    print()
