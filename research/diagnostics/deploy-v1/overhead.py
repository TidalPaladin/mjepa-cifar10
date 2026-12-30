"""Matched head-only per-exit costs excluding the encoder."""

import json
import random
import statistics
import time

import torch
import torch.nn.functional as F
from common import load, root
from heads import Adapter, Head


@torch.inference_mode()
def main():
    rng = random.Random(87)
    stats = {}
    for scope in ("global", "signal"):
        for b in (1, 32, 512):
            z = torch.randn((b, 384) if scope == "global" else (b, 64, 384), device="cuda")

            def apply(p, h, i):
                x = z
                if h == 2:
                    x = F.layer_norm(x, (384,)) * p["adapter.g"][i] + p["adapter.b"][i]
                if h >= 3 and i < 3:
                    y = x if h == 3 else F.silu(x @ p["adapter.a"][i])
                    x = x + y @ p["adapter.w"][i] + p["adapter.b"][i]
                return x @ p["w"][i if h == 0 else 0] + p["b"][i if h == 0 else 0]

            runs = {}
            for h in range(6):
                p = load(root / f"global{h}.pt")[0] if scope == "global" else load(root / f"signal-H{h}.pt")
                for i in (1, 3):
                    runs[h, i] = p
                    check = Head(Adapter(h), h, 10 if scope == "global" else 1, 384).cuda()
                    check.load_state_dict(p)
                    for j in range(4):
                        torch.testing.assert_close(
                            apply(p, h, j).reshape(-1, p["w"].size(-1)),
                            check(z.flatten(0, -2).expand(4, -1, -1))[j],
                            atol=1e-4,
                            rtol=1e-4,
                        )
                    stats[scope, b, h, i] = []
            for _ in range(5):
                for h, i in rng.sample(list(runs), len(runs)):
                    p = runs[h, i]
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    for _ in range(50):
                        apply(p, h, i)
                    torch.cuda.synchronize()
                    stats[scope, b, h, i].append((time.perf_counter() - start) * 20000)
    (root / "overhead.json").write_text(json.dumps({str(k): statistics.median(v) for k, v in stats.items()}, indent=2))


if __name__ == "__main__":
    main()
