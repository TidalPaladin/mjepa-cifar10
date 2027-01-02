"""Interleaved same-GPU measurements for all four EMA backbones."""

import csv
import statistics
import time
from pathlib import Path

import torch
from common import images
from models import build


@torch.inference_mode()
def run():
    models = {
        k: build(k, True).cuda().eval().requires_grad_(False).bfloat16() for k in ["j", "choice", "core", "suffix"]
    }
    raw = images()[:32]
    rows = []
    for grid, b in [(14, 32), (16, 32), (16, 1), (8, 32)]:
        x = torch.nn.functional.interpolate(raw[:b], size=(grid * 4, grid * 4), mode="bilinear").bfloat16()
        for n in (2, 3, 4):
            times = {k: [] for k in models}
            for j in range(10):
                order = list(models)
                for k in order[j % 4 :] + order[: j % 4]:
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    for _ in range(6):
                        z = models[k](x, iterations=n).visual_tokens
                    torch.cuda.synchronize()
                    elapsed = (time.perf_counter() - t) * 1000 / 6
                    if j >= 2:
                        times[k].append(elapsed)
                    assert z.isfinite().all()
            for k, v in times.items():
                rows.append(dict(arm=k, grid=grid, batch=b, visits=n, ms=statistics.median(v), times=v))
            print(grid, b, n, [round(statistics.median(v), 3) for v in times.values()], flush=True)
    with Path(__file__).with_name("latency.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


run()
