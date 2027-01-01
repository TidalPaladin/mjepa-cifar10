import json
import statistics
import sys
import time

import torch
import yaml

import scripts.pretrain  # noqa: F401
from mjepa_cifar10.prefix_moe import install


torch.manual_seed(712)
arm, method = sys.argv[1:3]
cfg = yaml.full_load(open("config/pretrain/vit-small-compass-loop-v3-j.yaml"))["backbone"]
if arm == "m1":
    cfg = yaml.full_load(open("config/pretrain/vit-small-prefix-moe-v1-m1.yaml"))["backbone"]
m = cfg.instantiate(device=torch.device("cuda"))
if method != "dense":
    install(m, dict(m1=9, m3=4, m4=8, m6=8)[arm], arm == "m6")
    m.get_block(3).mlp.fast = method == "fast"
print(arm, method, sum(p.numel() for p in m.parameters()), flush=True)
for grid, b in [(8, 512), (14, 32), (16, 32), (16, 1)]:
    for train in [False, True] if b > 1 else [False]:
        m.train(train)
        for scope in ["mlp", "encoder"]:
            x = (
                torch.randn(b, 3, grid * 4, grid * 4, device="cuda")
                if scope == "encoder"
                else torch.randn(b, grid**2 + 8, 384, device="cuda", requires_grad=train)
            )
            mod = m if scope == "encoder" else m.get_block(3).mlp

            def run():
                mod.zero_grad(set_to_none=True)
                x.grad = None
                with torch.set_grad_enabled(train), torch.autocast("cuda", torch.bfloat16):
                    y = mod(x)
                    if scope == "encoder":
                        y = y.visual_tokens
                if train:
                    y.float().square().mean().backward()

            for i in range(4):
                run()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            times = []
            for j in range(5):
                t = time.perf_counter()
                for i in range(4):
                    run()
                torch.cuda.synchronize()
                times.append((time.perf_counter() - t) * 250)
            print(
                json.dumps(
                    dict(
                        arm=arm,
                        method=method,
                        grid=grid,
                        b=b,
                        train=train,
                        scope=scope,
                        ms=statistics.median(times),
                        samples=times,
                        peak=torch.cuda.max_memory_allocated(),
                    )
                ),
                flush=True,
            )
