import csv
import json
from pathlib import Path


dest = Path(__file__).parent
records = []
for p in sorted(dest.glob("m*.*.log")):
    rows = [json.loads(line) for line in p.read_text().splitlines() if line.startswith('{"arm"')]
    print(p.name, len(rows))
    for r in rows:
        r["gpu"] = 1 if r["arm"] in ("m1", "m4") else 2
        records.append(r)
with (dest / "bench.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
    w.writeheader()
    w.writerows(records)
for arm in ("m1", "m3", "m4", "m6"):
    for scope in ["mlp", "encoder"]:
        for train in (False, True):
            a, b = [
                [r["ms"] for r in records if (r["arm"], r["method"], r["scope"], r["train"]) == (arm, m, scope, train)]
                for m in ("split", "fast")
            ]
            print(arm, scope, train, [round((1 - y / x) * 100, 1) for x, y in zip(a, b)])
