"""Same-GPU comparison with loaded BF16 checkpoints, no autocast conversion overhead."""

import csv
import statistics
import sys
import time
from pathlib import Path

import torch
from common import images
from prefix_engine import Engine


base = Path(__file__).parent


@torch.inference_mode()
def measure(k):
    p = (
        Path("logs/research")
        / {"d": "compass-loop-v1/runs/pretrain-d-fixed-seed0", "j": "compass-loop-v3/runs/pretrain-j-norms-seed0"}.get(
            k, f"prefix-moe-v1/runs/pretrain-{k}-seed0"
        )
        / "checkpoint.pt"
    )
    model = Engine(p).m.bfloat16()
    x0 = images()[:32]
    rows = []
    for grid, b in [(8, 32), (14, 32), (16, 32), (16, 1)]:
        x = torch.nn.functional.interpolate(x0[:b], size=(grid * 4, grid * 4), mode="bilinear").bfloat16()
        bank = model.get_block(3).mlp
        for visits in [2, 3, 4]:
            methods = (
                ["fast", "split"] if k.startswith("m") and visits == 4 else ["fast"] if k.startswith("m") else ["dense"]
            )
            samples = {m: [] for m in methods}
            for j in range(7):
                for m in methods if j % 2 == 0 else methods[::-1]:
                    if m != "dense":
                        bank.fast = m == "fast"
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    for _ in range(6):
                        out = model(x, iterations=visits).visual_tokens
                    torch.cuda.synchronize()
                    if j >= 2:
                        samples[m].append((time.perf_counter() - t) * 1e3 / 6)
                    assert out.isfinite().all()
            for m, times in samples.items():
                rows.append(
                    dict(arm=k, grid=grid, batch=b, visits=visits, method=m, ms=statistics.median(times), times=times)
                )
                print(k, grid, b, visits, m, round(statistics.median(times), 3), flush=True)
    with (base / f"{k}-latency.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


for key in sys.argv[2:]:
    measure(key)
