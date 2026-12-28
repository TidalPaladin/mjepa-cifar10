"""Measure forward and backward on a fixed augmented batch. Never step or mutate saved weights."""

import gc
import json
import statistics
import sys
from pathlib import Path

import torch
import yaml


sys.path.insert(0, str(Path.cwd()))
from mjepa_cifar10.data import get_train_dataloader
from scripts.pretrain import instantiate_jepa


torch.manual_seed(0)
x, y = next(iter(get_train_dataloader([32, 32], 512, Path("/mnt/data/cifar10"), 0, 0, 1, order_seed=0)))
x, y = x.cuda(), y.cuda()


def bench(key):
    torch.manual_seed(0)
    cfg = yaml.full_load(Path(f"config/pretrain/masked-jepa-v1-{key}.yaml").read_text())
    m = instantiate_jepa(cfg["backbone"], cfg["jepa"], torch.device("cuda"))

    def event():
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        return e

    samples = []

    def wrap(fn, label):
        def timed(*a, **kw):
            start = event()
            v = fn(*a, **kw)
            spans.append((label, start, event()))
            return v

        return timed

    m.student.forward = wrap(m.student.forward, "encoder")
    if m.teacher is not None:
        m.teacher.forward = wrap(m.teacher.forward, "encoder")
    m.predictor.forward_heads = wrap(m.predictor.forward_heads, "predictor")
    for i in range(15):
        m.zero_grad(set_to_none=True)
        spans = []
        start = event()
        out = m(x, 2, 0)
        loss = m.compute_losses(out, i, 0).reduce() + torch.nn.functional.cross_entropy(out.probes["cls"], y)
        middle = event()
        loss.backward()
        end = event()
        end.synchronize()
        record = {name: sum(a.elapsed_time(b) for n, a, b in spans if n == name) for name in ("encoder", "predictor")}
        record.update(backward=middle.elapsed_time(end), total=start.elapsed_time(end))
        if i >= 5:
            samples.append(record)
    print(
        json.dumps(
            dict(case=key, ms={k: statistics.median(r[k] for r in samples) for k in samples[0]}, samples=samples)
        ),
        flush=True,
    )


for k in sys.argv[1]:
    bench(k)
    gc.collect()
    torch.cuda.empty_cache()
