"""Paired routing timing with frozen BF16 checkpoints. No host transfers in timed code."""

import csv
import statistics
import sys
import time
from pathlib import Path

import torch
from common import images
from models import build

from mjepa_cifar10.prefix_kernels import project
from mjepa_cifar10.routing import ExpertChoice, ReuseViT


dest = Path(__file__).parent


@torch.no_grad()
def bench(arm):
    m = build(arm, True).eval().requires_grad_(False).cuda().bfloat16()
    core = isinstance(m, ReuseViT)
    source = images()[:32]
    results = []
    for grid, b in [(8, 32), (14, 32), (16, 32), (16, 1)]:
        x = torch.nn.functional.interpolate(source[:b], size=(grid * 4, grid * 4), mode="bilinear").bfloat16()

        def record(part, policy, times):
            results.append(
                dict(arm=arm, part=part, policy=policy, grid=grid, batch=b, ms=statistics.median(times), times=times)
            )

        keys = ["fresh", "reuse"] if core else ["choice", "batch"] if arm == "choice" else ["top1"]
        samples = {k: [] for k in keys}
        for j in range(9):
            for key in keys if j % 2 == 0 else keys[::-1]:
                if core:
                    m.reuse = key == "reuse"
                elif arm == "choice":
                    m.get_block(3).mlp.batch_choice = key == "batch"
                torch.cuda.synchronize()
                t = time.perf_counter()
                for _ in range(8):
                    y = m(x).visual_tokens
                torch.cuda.synchronize()
                dt = (time.perf_counter() - t) * 125
                if j >= 2:
                    samples[key].append(dt)
                assert y.isfinite().all()
        for key, values in samples.items():
            record("encoder", key, values)
        print(arm, grid, b, [round(statistics.median(t), 3) for t in samples.values()], flush=True)
        if b == 1:
            continue

        def timed(label, fn):
            for _ in range(6):
                fn()
            times = []
            for _ in range(7):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(32):
                    fn()
                end.record()
                end.synchronize()
                times.append(start.elapsed_time(end) / 32)
            record(label, "first-visit", times)

        # Isolate the first bank on its actual input, excluding normalization.
        bank = m.get_block(4 if core else 3).mlp
        if arm == "choice":
            bank.batch_choice = False
        if core:
            m.reuse = True
        traces = []
        with bank.router.register_forward_pre_hook(lambda mod, args: traces.append(args[0])):
            m(x)
        z = traces[0].view(b, -1, 384)
        flat = z.flatten(0, 1)

        def choose():
            p = bank.router(z).float().softmax(-1)
            return bank.select(p) if isinstance(bank, ExpertChoice) else p.max(-1)

        timed("router_and_selection", choose)
        _, route = choose()
        r = route.flatten()
        if isinstance(bank, ExpertChoice):
            order = r
            counts = r.new_full((4,), len(r) // 4, dtype=torch.int32)

            def layout():
                return r.new_zeros(len(r), dtype=torch.float32).scatter_add_(
                    0, r, torch.ones_like(r, dtype=torch.float32)
                )
        else:

            def layout():
                order = r.argsort()
                counts = r.new_zeros(bank.count, dtype=torch.int32).scatter_add_(
                    0, r, torch.ones_like(r, dtype=torch.int32)
                )
                return order, counts, torch.empty_like(r).scatter_(0, order, torch.arange(len(r), device="cuda"))

            order, counts, inverse = layout()
        timed("multiplicity" if arm == "choice" else "sort_counts_inverse", layout)
        timed("gather", lambda: flat.index_select(0, order))
        h = flat.index_select(0, order)
        ends = counts.cumsum(0, dtype=torch.int32)
        timed("experts_with_activation", lambda: bank.expert_outputs(h, counts, None))
        for name, layers in [("up", bank.up), ("down", bank.down)]:
            w = [layer.weight for layer in layers]
            bias = [layer.bias for layer in layers]
            a = h if name == "up" else h.new_ones(len(h), w[0].size(1))
            timed(name + "_gemm", lambda: project(a, ends, w, bias))
    with (dest / f"{arm}-timing.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


for key in sys.argv[2:]:
    bench(key)
