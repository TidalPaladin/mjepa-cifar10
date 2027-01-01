"""Frozen visual readout. Token age counts actual visits including the initial dense visit."""

from pathlib import Path

import torch
from common import load
from core import apply, arm, sha


dest = Path(__file__).resolve().parent
previous = Path("/mnt/data/token-align-v1")
methods = ["raw", "r32", "r64", "age", "strength", "both"]
cal = ["1", "12", "123", "1234", "12-500", "123-500", "1234-500"]
sparse = ["123-750", "1234-250", "1234-750", "1234-front", "1234-late", "12334-500"]


def counts(x, hist):
    age = torch.ones_like(x[:, :, 0], dtype=torch.float32)
    for idx in hist:
        age.scatter_add_(1, idx, torch.ones_like(idx, dtype=torch.float32))
    return age


def design(age, hist):
    depth = len(hist) + 1
    budget = (1 + sum(t.shape[1] / age.shape[1] for t in hist)) / depth
    a = (4 - age) / 3
    b = (4 - depth) / 3
    c = 1 - budget
    ones = torch.ones_like(a)
    return torch.stack((ones, a, a * a, b * ones, c * ones, a * b, a * c, c * c * ones), -1)


def residual(x, op):
    a, b, c = op
    return (x @ a) @ b + c


def delta(x, age, maps, by_age):
    if not by_age:
        return residual(x, maps["r32"])
    return sum((age == i).unsqueeze(-1) * residual(x, maps[i]) for i in (1, 2, 3))


def correct(x, hist, path, maps, key):
    if key == "raw" or ("-" not in path and len(path) >= 4):
        return x
    if key in ("r32", "r64"):
        if "-" not in path and len(path) == 3:
            return x
        return apply(x, maps[key])
    age = counts(x, hist)
    d = delta(x, age, maps, key != "strength")
    if key != "age":
        gain = (design(age, hist) * maps[key]).sum(-1, keepdim=True).clamp(0, 1.5)
        d = d * gain
    return x + d


def bundle():
    r = load(dest / f"{arm}-age.pt")
    assert r["sha"] == sha
    return r["maps"]
