"""Compare switchable routing on the same weights, independently of optimizer and data loading."""

import json
import statistics
import time
from pathlib import Path

import torch
from models import build


torch.manual_seed(31)
m = build("reuse", True).train().cuda()
x = torch.randn(512, 3, 32, 32, device="cuda")
mask = m.create_mask(x, 0.5, 2, roll=True)
records = {}
for training in (False, True):
    m.train(training)

    def run(method):
        m.reuse = method == "reuse"
        for pos in (4, 5):
            m.get_block(pos).mlp.fast = method != "split"
        m.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training), torch.autocast("cuda", torch.bfloat16):
            y = m(x, mask=mask if training else None).visual_tokens
        if training:
            y.float().square().mean().backward()

    samples = {k: [] for k in ["split", "fresh", "reuse"]}
    for i in range(9):
        order = list(samples)
        for k in order[i % 3 :] + order[: i % 3]:
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(5):
                run(k)
            torch.cuda.synchronize()
            if i >= 2:
                samples[k].append((time.perf_counter() - start) * 200)
    print(training, {k: statistics.median(v) for k, v in samples.items()}, flush=True)
    records["masked_student" if training else "full_teacher"] = samples
Path(__file__).with_name("train_time.json").write_text(json.dumps(records, indent=2))
