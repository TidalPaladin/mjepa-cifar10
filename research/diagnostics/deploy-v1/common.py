import json
import os
import sys
from pathlib import Path

import mjepa  # noqa: F401
import torch
import yaml

from mjepa_cifar10.data import get_val_dataloader


base = Path("/mnt/data/deploy-v1")
name = sys.argv[1]
if name not in ("A", "J", "T"):
    raise ValueError("Expected A, J or T")
root = base / name
ref = Path("/mnt/data/compass-loop-v7/reference")
runs = dict(
    A="../../cifar-rotary-study/mjepa-cifar10/logs/research/compass-init-v1/runs/pretrain-d-orthogonal-seed0",
    J="logs/research/compass-loop-v3/runs/pretrain-j-norms-seed0",
    T="logs/research/compass-loop-v6/runs/pretrain-t-wide-seed0",
)
torch.manual_seed(0)


def load(p, device="cuda"):
    return torch.load(p, weights_only=True, map_location=device)


def model():
    p = Path(runs[name])
    m = yaml.full_load((p / "config.yaml").read_text())["backbone"].instantiate()
    m.load_state_dict(torch.load(p / "checkpoint.pt", map_location="cpu", weights_only=True, mmap=True)["teacher"])
    return m.eval().requires_grad_(False).cuda()


def dataset():
    return get_val_dataloader([32, 32], 512, Path(os.environ["CIFAR10_ROOT"]), 0).dataset


ids = json.loads((ref / "indices.json").read_text())


def step(m, h, r, i):
    a, b, k = (4, 6, i) if name == "J" else (4 + 2 * i, 6 + 2 * i, 0)
    h = m._run_blocks(h, r, a, b, k)
    f = m.output_norm(h)
    return h, torch.cat([f[:, :1], f[:, 8:]], 1)


def trace(m, x):
    h, _, r = m._prepare_encoder(x)
    h = m._run_blocks(h, r, 0, 4, 0)
    feats = []
    for i in range(4):
        h, z = step(m, h, r, i)
        feats.append(z)
    return torch.stack(feats)


def images():
    return torch.stack([x for x, _ in dataset()]).cuda()


def pool(z):
    return (z[..., 0, :].float() + z[..., 1:, :].float().mean(-2)) * 0.5
