import json
import math
import sys
from pathlib import Path


for run in sorted((Path("logs/research") / sys.argv[1] / "runs").glob("pretrain-*")):
    if not (run / "metrics.jsonl").exists():
        continue
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert all(math.isfinite(v) for r in rows for v in r.values() if isinstance(v, float))
    rr = [r for r in rows if "routing/balance" in r]
    if not rr:
        continue

    def get(prefix):
        return [v for k, v in rr[-1].items() if k.startswith("routing/" + prefix)]

    print(
        run.name,
        len(rr),
        round(min(get("load")), 4),
        round(max(get("load")), 4),
        min(get("grad")),
        get("router_grad"),
        flush=True,
    )
    assert abs(sum(get("load")) - 1) < 1e-5 and min(get("grad")) > 0 and min(get("router_grad")) > 0
