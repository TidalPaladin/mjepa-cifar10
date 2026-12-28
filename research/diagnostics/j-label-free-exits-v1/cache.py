"""Freeze the existing training partition, strip labels, and cache the EMA exits."""

import json
from pathlib import Path

import mjepa  # noqa: F401
import torch
import yaml

from mjepa_cifar10.data import get_val_dataloader


root = Path("/mnt/data/j-label-free-exits-v1")
old = Path("/mnt/data/j-exits/probes")
run = Path("logs/research/compass-loop-v3/runs/pretrain-j-norms-seed0")


def model():
    cfg = yaml.full_load((run / "config.yaml").read_text())["backbone"]
    m = cfg.instantiate()
    state = torch.load(run / "checkpoint.pt", map_location="cpu", mmap=True, weights_only=True)
    m.load_state_dict(state["teacher"])
    return m.requires_grad_(False).eval().cuda()


def dataset():
    return get_val_dataloader([32, 32], 512, Path("/mnt/data/cifar10"), 0).dataset


@torch.inference_mode()
def extract():
    val = dataset()
    train = sorted(set(range(50000)) - set(val.indices))
    assert len(train) == 45000
    torch.manual_seed(0)
    ids = torch.tensor(train)[torch.randperm(45000)]
    json.dump(ids.tolist(), open(root / "indices.json", "w"))
    m = model()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i, b in enumerate(ids.split(500)):
            x = torch.stack([val.dataset[int(j)][0] for j in b]).cuda()
            z = torch.stack([torch.cat([f.cls_tokens, f.visual_tokens], 1) for f in m.forward_iterations(x)])
            assert z.shape == (4, len(b), 65, 384) and torch.isfinite(z).all()
            torch.save(z.bfloat16().cpu(), root / f"cache-{i:02}.pt")
            if i % 20 == 0:
                print(i, flush=True)


if __name__ == "__main__":
    extract()
