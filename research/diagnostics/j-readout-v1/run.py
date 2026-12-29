"""Matched policies. Readout predictions never affect gating or subsequent passes."""

import json
import random
import statistics
import time
from pathlib import Path

import torch
from bench import infer
from cache import dataset, model
from policy import score
from readout import Adapter, read, root, source
from torch import nn


def load():
    mods = nn.ModuleDict({key: nn.ModuleList([Adapter(key) for _ in range(3)]) for key in ("C", "P", "patch")})
    mods.load_state_dict(torch.load(root / "readouts.pt", weights_only=True, map_location="cpu"))
    mods.cuda().eval().requires_grad_(False)
    heads, scales = torch.load(source / "weights.pt", weights_only=True, map_location="cuda")
    sup, thresholds = torch.load(
        Path("/mnt/data/compass-exits-v1/reference/reference-heads.pt"), weights_only=True, map_location="cuda"
    )
    for k, t in json.loads((source / "thresholds.json").read_text()).items():
        if k.startswith("I"):
            assert thresholds[k] == t
    return mods, (heads, scales, sup, thresholds)


def route(m, x, key, kind, mods, args):
    def compute(z, prev, i, key, heads, scales, sup):
        if i == 3:
            return z, None, None
        if key[0] == "S":
            logits = (z[:, 0] - sup["mu"][i]) @ sup["w"][i]
            s = -(logits * sup["scales"][i]).softmax(-1).amax(1)
        else:
            assert key[0] == "I"
            s, _ = score("I", z, None, None, heads[i], scales)
        return read(z, i, kind, mods, heads), s, None

    return infer(m, x, key, args, compute=compute)


def inputs():
    val = dataset()
    return torch.stack([x for x, _ in val]).cuda()


@torch.inference_mode()
def main():
    mods, args = load()
    m = model()
    images = inputs()
    params = {k: sum(p.numel() for p in v.parameters()) for k, v in mods.items()}
    params["L"] = sum(q[k].numel() for q in args[0] for k in ["map", "bc", "bp"])
    params["gate"] = sum(w.numel() for q in args[0] for k in ["ic", "ip"] for w in q[k]) + 2
    params["encoder"] = sum(p.numel() for n, p in m.named_parameters() if not n.startswith("heads."))
    print(params, flush=True)
    (root / "params.json").write_text(json.dumps(params))
    keys = ["A"] + [k + "-" + a for k in args[-1] if k != "A" for a in "LCPD"]

    def run(b, k):
        key, _, kind = k.partition("-")
        return route(m, b, key, kind, mods, args)

    rng = random.Random(0)
    batches = list(images.split(512))
    times = {k: [] for k in keys}
    for k in keys:
        run(batches[0], k)
        run(batches[-1], k)
    for r in range(3):
        for k in rng.sample(keys, len(keys)):
            torch.cuda.synchronize()
            start = time.perf_counter()
            for b in batches:
                run(b, k)
            torch.cuda.synchronize()
            times[k].append((time.perf_counter() - start) * 1e6 / len(images))
        (root / "times.json").write_text(json.dumps(times, indent=2))
        print("sweep", r, statistics.median(times["A"]), flush=True)
    counts = {}
    for k in keys:
        calls = []
        with m.blocks[4].register_forward_pre_hook(lambda mod, inputs: calls.append(len(inputs[0]))):
            c = torch.cat([run(b, k)[1] for b in batches])
        assert sum(calls) == int(c.sum())
        key = k.split("-")[0]
        if key in counts:
            assert torch.equal(c.cpu(), counts[key])
        else:
            counts[key] = c.cpu()
            counts[key + "flip"] = torch.cat([run(b.flip(-1), k)[1] for b in batches]).cpu()
        print(k, round(statistics.median(times[k]), 2), float(c.float().mean()), flush=True)
    torch.save(counts, root / "counts.pt")


if __name__ == "__main__":
    main()
