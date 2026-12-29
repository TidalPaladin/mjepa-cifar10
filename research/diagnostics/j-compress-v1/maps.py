from pathlib import Path

import torch


out = Path("/mnt/data/j-compress-v1")
old = Path("/mnt/data/j-readout-v1")
methods = ["concat", "cls", "mean", "average", "shared", "pca", "split", "rotate", "ridge", "rank64"]


def project(x, i, k, weights):
    if k == "concat":
        return x
    if k == "cls" or (k in ("rank64", "ridge") and i == 3):
        return x[:, :384]
    if k == "mean":
        return x[:, 384:]
    if k == "average":
        return 0.5 * (x[:, :384] + x[:, 384:])
    w = weights[k][0 if k == "shared" else i]
    if k == "rank64":
        return x[:, :384] + torch.addmm(w[2], x @ w[0], w[1])
    return torch.addmm(w[1], x, w[0])
