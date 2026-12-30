"""Initial full JEPA forward and backward cost on synthetic data without optimizer or I/O."""

import gc
import json
import random
import sys
from pathlib import Path

import torch
import yaml


sys.path.insert(0, str(Path.cwd()))
from scripts.pretrain import instantiate_jepa


d = Path("/mnt/data/compass-gram-v1")


def run(p):
    torch.manual_seed(0)
    cfg = yaml.full_load(p.read_text())
    code = p.stem.split("-")[-2].upper()
    if p.stem.endswith("-j"):
        code = "J0"
        cfg["jepa"].use_gram_anchoring = False
        cfg["jepa"].gram_start_epoch = None
    epoch = 200 if code == "AB" else 0
    m = instantiate_jepa(cfg["backbone"], cfg["jepa"], torch.device("cuda"))
    if code == "AB":
        m.update_gram_teacher(100)
    assert (m.gram_teacher is not None) == (code == "AB")
    x = torch.randn(512, 3, 32, 32, device="cuda")

    def step():
        m.zero_grad(set_to_none=True)
        out = m(x, 2, epoch)
        loss = m.compute_losses(out, 0, epoch).reduce() + out.probes["cls"].float().square().mean()
        loss.backward()
        return loss.detach()

    for _ in range(5):
        assert step().isfinite()
    torch.cuda.synchronize()
    m.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    start = torch.cuda.memory_allocated()
    stamps = [torch.cuda.Event(enable_timing=True) for _ in range(21)]
    stamps[0].record()
    for e in stamps[1:]:
        step()
        e.record()
    torch.cuda.synchronize()
    ms = torch.tensor([a.elapsed_time(b) for a, b in zip(stamps, stamps[1:])])
    return code, dict(
        start=start / 2**20,
        peak=torch.cuda.max_memory_allocated() / 2**20,
        median=ms.median().item(),
        p90=ms.quantile(0.9).item(),
    )


files = [Path("config/pretrain/vit-small-compass-loop-v3-j.yaml")] + [
    p for p in sorted(Path("config/pretrain").glob("vit-small-compass-gram-v1-*.yaml")) if "smoke" not in p.name
]
r = random.Random(80)
out = {}
for i in range(3):
    for p in r.sample(files, len(files)):
        k, row = run(p)
        out.setdefault(k, []).append(row)
        print(k, row, flush=True)
        (d / "isolated.json").write_text(json.dumps(out, indent=2))
        gc.collect()
        torch.cuda.empty_cache()
