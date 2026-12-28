"""Compare aligned outputs using the original evaluation and batch compaction."""

import json
import sys
from functools import partial
from pathlib import Path

import bench
import evaluate
import torch
from policy import adapt
from risk import risk


root = Path("/mnt/data/j-label-free-exits-v2")


def load():
    heads, scales, supervised, thresholds = bench.load()
    params = torch.load(root / "weights.pt", weights_only=True, map_location="cuda")
    limits = {k: v for k, v in thresholds.items() if k[0] in "AIS"}
    limits.update(json.loads((root / "thresholds.json").read_text()))
    return heads, (scales, params), supervised, limits


def decide(z, prev, i, key, heads, parameters, sup):
    scales, weights = parameters
    if i == 3 or key[0] == "I":
        return bench.compute(z, prev, i, key, heads, scales, sup)
    y = adapt(z, heads[i])
    if key[0] == "S":
        _, s, _ = bench.compute(z, prev, i, key, heads, scales, sup)
    else:
        s = risk(key[0], z, y, i, heads[i], weights)
    return y, s, None


infer = partial(bench.infer, compute=decide)
if __name__ == "__main__":
    if "evaluate" in sys.argv:
        evaluate.main(dest=root, load=load, infer=infer)
    else:
        bench.main(root=root, load=load, infer=infer)
