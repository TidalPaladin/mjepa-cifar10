import json
import math
import sys
from pathlib import Path


for p in sorted((Path("logs/research") / sys.argv[1] / "runs").glob("pretrain-*/metrics.jsonl")):
    rows = list(map(json.loads, p.read_text().splitlines()))
    assert all(math.isfinite(v) for r in rows for v in r.values() if isinstance(v, float))
    rr = [r for r in rows if "routing/balance" in r or "core0/routing/balance" in r]
    if not rr:
        continue
    for prefix in [""] if "reuse" not in str(p) else ["core0/", "core1/"]:

        def get(key):
            return [v for k, v in rr[-1].items() if k.startswith(prefix + "routing/" + key)]

        print(
            p.parent.name,
            prefix,
            len(rr),
            round(min(get("load")), 3),
            round(max(get("load")), 3),
            min(get("grad_")),
            get("router_grad"),
            get("all_miss"),
            get("global_miss"),
        )
        assert abs(sum(get("load")) - 1) < 1e-5
