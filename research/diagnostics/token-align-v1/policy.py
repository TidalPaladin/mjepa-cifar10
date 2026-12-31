"""Exploratory policy specified after inspecting the initial probe results."""

from core import apply


def use_map(path):
    return "-" in path or len(path) <= 2


def read(z, visual, pooled, path):
    v = z[:, 8:]
    p = (z[:, 0] + v.mean(1)) * 0.5
    if use_map(path):
        return p @ pooled["proj"] + pooled["bias"], apply(v, visual)
    return p, v
