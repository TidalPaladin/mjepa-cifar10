import hashlib
import sys
from pathlib import Path

import torch
from routed import Engine


root = Path(__file__).resolve().parent
arm = sys.argv[2]
assert arm in ("j", "g")
old = Path("/mnt/data/compass-drop-v2")
ck = (
    Path("logs/research")
    / ("compass-loop-v3/runs/pretrain-j-norms-seed0" if arm == "j" else "compass-drop-v2/runs/pretrain-g-seed0")
    / "checkpoint.pt"
)
with ck.open("rb") as f:
    sha = hashlib.file_digest(f, "sha256").hexdigest()


class Encoder(Engine):
    def out(self, h):
        return self.m.output_norm(h)


fitpaths = ["1", "12", "123", "1234-500"]
paths = fitpaths + [
    "1234",
    "13",
    "124",
    "12334",
    "123334",
    "12-500",
    "123-500",
    "123-750",
    "1234-250",
    "1234-750",
    "1234-front",
    "1234-late",
    "12334-500",
]


def apply(x, op):
    a, b, c = op
    delta = x @ a
    if b is not None:
        delta = delta @ b
    return x + delta + c


def correct(x, maps, key, path):
    if key in ("raw", "pooled") or path == "1234":
        return x
    if key == "shared":
        return apply(x, maps[key])
    glob, vis = maps[key]
    return torch.cat((apply(x[:, :8], glob), apply(x[:, 8:], vis)), 1)
