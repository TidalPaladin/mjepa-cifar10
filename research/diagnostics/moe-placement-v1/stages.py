"""Locate changes in mirrored retrieval across the full forward sequence."""

import csv
import sys
from contextlib import ExitStack
from pathlib import Path

import torch
from common import images
from models import build
from probe import spatial


@torch.no_grad()
def run(arm):
    m = build(arm, True).cuda().eval().requires_grad_(False)
    xs = images()
    stages = []
    labels = []
    for x in xs.split(250):
        cache = []

        def collect(name):
            def hook(module, args):
                cache.append((name, args[0]))

            return hook

        with ExitStack() as stack, torch.autocast("cuda", torch.bfloat16):
            for i, b in enumerate(m.blocks):
                stack.enter_context(b.register_forward_pre_hook(collect(f"{i + 1}-input")))
                stack.enter_context(b.mlp.register_forward_pre_hook(collect(f"{i + 1}-post-attention")))
            z = m(torch.cat([x, x.flip(-1)])).visual_tokens
            assert len(cache) == 24
            labels = [name for name, _ in cache] + ["final"]
            vs = [m.output_norm(t)[:, 8:].bfloat16() for _, t in cache] + [z.bfloat16()]
        stages.append(torch.stack([spatial(v[:250], v[250:]) for v in vs]))
    stats = torch.cat(stages, 2).mean(2)
    with Path(__file__).with_name(arm + "-stages.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["stage", "physical_block_point", "mirror", "margin"])
        for i, (name, (score, gap)) in enumerate(zip(labels, stats.tolist(), strict=True)):
            w.writerow([i, name, score * 100, gap])
    print(arm, [round(t, 2) for t in (stats[:, 0] * 100).tolist()], flush=True)


for k in sys.argv[2:]:
    run(k)
