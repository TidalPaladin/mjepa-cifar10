"""Align final CLS and each patch using the last executed normalization slot."""

import hashlib
from pathlib import Path

import torch
from common import base, dataset, ids, load, root, runs
from probe import spatial
from routed import Engine
from schedule import cases, dest


def align(x, y):
    x = x.double()
    delta = y.double() - x
    u = x.mean(0)
    v = delta.mean(0)
    x = x - u
    c = x.T @ x
    w = torch.linalg.solve(c + 0.01 * c.diagonal().mean() * torch.eye(384, device=x.device), x.T @ (delta - v))
    return (torch.eye(384, device=x.device) + w).float(), (v - u @ w).float()


def fit():
    trace = torch.cat([load(root / f"cache-{i}.pt") for i in range(80, 90)], 1)
    assert trace.shape == (4, 5000, 65, 384)
    maps = []
    for a in trace[:3]:
        maps.append((align(a[:, 0], trace[3, :, 0]), align(a[:, 1:].flatten(0, 1), trace[3, :, 1:].flatten(0, 1))))
    torch.save(maps, dest / "alignment.pt")
    return maps


def adapt(z, hist, path, maps):
    c = z[:, :1]
    if int(path[-1]) < 4:
        w, b = maps[int(path[-1]) - 1][0]
        c = c @ w + b
    patch = z[:, 1:]
    last = torch.ones(patch.shape[:2], device=patch.device, dtype=torch.long)
    for slot, idx in zip(path[1:], hist, strict=True):
        last.scatter_(1, idx, int(slot))
    for slot in sorted(set(path) - {"4"}):
        w, b = maps[int(slot) - 1][1]
        patch = torch.where((last == int(slot)).unsqueeze(-1), patch @ w + b, patch)
    return torch.cat([c, patch], 1)


@torch.no_grad()
def main():
    ref = load(Path("/mnt/data/compass-gram-v1/J/frozen.pt"))
    assert hashlib.file_digest((Path(runs["J"]) / "checkpoint.pt").open("rb"), "sha256").hexdigest() == ref["sha"]
    maps = fit()
    engine = Engine()
    ds = dataset()
    val = list(ds.indices)
    assert not set(ids) & set(val)
    images, _, idx = load(base / "val.pt", "cpu")
    assert idx == val
    x = torch.stack([ds.dataset[int(i)][0] for i in val])
    x = torch.cat([x, x.flip(-1), images.flatten(0, 1)]).cuda()
    assert len(x) == 20000
    h0 = ref["dense"]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        starts = [engine.start(b) for b in x.split(500)]
    print("cached", len(starts), flush=True)
    for case in cases:
        f = dest / f"aligned-{case}.pt"
        if f.exists():
            continue
        pooled = []
        patches = []
        signals = []
        for j, (h, r) in enumerate(starts):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z, hist = engine.run(h, r, case)
            z = z.bfloat16().float()
            z = adapt(z, hist, case.split("-")[0], maps)
            if j < 10:
                cls = z[:, 0]
                mean = z[:, 1:].mean(1)
                pooled.append(torch.stack([cls, mean, (cls + mean) / 2]))
            if j < 20:
                patches.append(z[:, 1:].bfloat16())
            if j >= 20:
                signals.append((z[:, 1:] @ h0["w"][3] + h0["b"][3]).squeeze(-1))
        flip = torch.cat([spatial(a.float(), b.float()) for a, b in zip(patches[:10], patches[10:], strict=True)], -1)
        info = dict(z=torch.cat(pooled, 1), flip=flip, scores=torch.cat(signals))
        assert all(t.isfinite().all() for t in info.values())
        torch.save({k: v.cpu() for k, v in info.items()}, f.with_suffix(".tmp"))
        f.with_suffix(".tmp").replace(f)
        print(case, round(flip[0].mean().item() * 100, 2), flush=True)


if __name__ == "__main__":
    main()
