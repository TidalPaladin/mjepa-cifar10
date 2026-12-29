"""Readouts use only current-exit features and never alter the recurrent state."""

from pathlib import Path

import torch
from torch import nn


root = Path("/mnt/data/j-readout-v1")
source = Path("/mnt/data/j-label-free-exits-v1")


def shard(i):
    return torch.load(source / f"cache-{i:02}.pt", weights_only=True, map_location="cuda")


class Adapter(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        width = 64 if kind == "patch" else 128
        self.net = nn.Sequential(nn.Linear(768 if kind == "P" else 384, width), nn.SiLU(), nn.Linear(width, 384))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return x[..., :384] + self.net(x)


def pooled(z):
    return torch.cat((z[:, 0], z[:, 1:].mean(1)), dim=-1)


def read(z, i, kind, modules, linear):
    if i == 3 or kind == "R":
        return z
    if kind == "L":
        from policy import adapt

        return adapt(z, linear[i])
    cls = modules["C"][i](z[:, 0]) if kind == "C" else modules["P"][i](pooled(z))
    patches = modules["patch"][i](z[:, 1:]) if kind == "D" else z[:, 1:]
    return torch.cat((cls[:, None], patches), 1)
