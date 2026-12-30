"""Measure depth extrapolation without relying on new budgets for training."""

import csv
import math
from pathlib import Path

import torch
from common import base, dataset, load, root
from probe import spatial
from routed import Engine
from schedule import dest


@torch.no_grad()
def main():
    e = Engine()
    ds = dataset()
    val = list(ds.indices)
    images, _, idx = load(base / "val.pt", "cpu")
    assert idx == val
    x = torch.stack([ds.dataset[int(i)][0] for i in val])
    x = torch.cat([x, x.flip(-1), images[1]]).cuda()
    y = load(root / "labels.pt")[45000:]
    ref = load(Path("/mnt/data/compass-gram-v1/J/frozen.pt"))
    u, w = ref["params"][2]
    head = ref["dense"]
    info = load(base / "val.pt", "cpu")[1]
    mask = info["patch"].cuda()

    def visit(h, r, slot, depth):
        for j in range(2):
            h = e.blocks[2 * (slot - 2) + j](h, r[4 + j], None, math.sqrt((5 + j) / (5 + j + 2 * (depth - 1))))
        return h

    with torch.autocast("cuda", dtype=torch.bfloat16):
        starts = [e.start(b) for b in x.split(500)]
        states = [e.m._run_blocks(h, r, 4, 6, 1) for h, r in starts]
        states = [e.m._run_blocks(h, r, 4, 6, 2) for h, (_, r) in zip(states, starts, strict=True)]
    with (dest / "stress.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["path", "visits", "accuracy", "delta", "lower", "upper", "agreement", "mirror", "localization", "rms"]
        )
        for path in ["repeat_final", "keep_ending"]:
            current = states.copy()
            for n in range(4, 33):
                outs = []
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    for j, (h, (_, r)) in enumerate(zip(current, starts, strict=True)):
                        if path == "keep_ending" and n > 4:
                            h = visit(h, r, 3, n - 1)
                            current[j] = h
                        out = visit(h, r, 4, n)
                        if path == "repeat_final":
                            current[j] = out
                        outs.append(e.out(out).bfloat16())
                z = torch.cat(outs)
                assert z.isfinite().all()
                pool = (z[:5000, 0].float() + z[:5000, 1:].float().mean(1)) / 2
                pred = ((pool - u[3]) @ w[3]).argmax(-1)
                if n == 4:
                    baseline = pred
                hit = pred == y
                diff = (hit.double() - (baseline == y).double()) * 100
                mid = diff.mean().item()
                half = 1.96 * diff.std().item() / len(y) ** 0.5
                mirror = torch.cat(
                    [
                        spatial(a.float(), b.float())[0]
                        for a, b in zip(z[:5000, 1:].split(500), z[5000:10000, 1:].split(500), strict=True)
                    ]
                ).mean()
                signal = (z[10000:, 1:].float() @ head["w"][3] + head["b"][3]).squeeze(-1).argmax(-1)
                loc = mask[torch.arange(len(y), device="cuda"), signal]
                writer.writerow(
                    [
                        path,
                        n,
                        hit.float().mean().item() * 100,
                        mid,
                        mid - half,
                        mid + half,
                        (pred == baseline).float().mean().item() * 100,
                        mirror.item() * 100,
                        loc.float().mean().item() * 100,
                        out.float().square().mean().sqrt().item(),
                    ]
                )
                f.flush()
                del z, outs
                if n % 4 == 0:
                    print(path, n, mid, flush=True)


if __name__ == "__main__":
    main()
