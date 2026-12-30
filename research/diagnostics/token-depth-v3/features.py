"""Cache only pooled features, spatial measurements and fixed dense scores."""

import hashlib
from pathlib import Path

import torch
from common import base, dataset, ids, load, runs
from probe import spatial
from routed import Engine
from schedule import cases, dest


@torch.no_grad()
def main():
    ref = load(Path("/mnt/data/compass-gram-v1/J/frozen.pt"))
    assert hashlib.file_digest((Path(runs["J"]) / "checkpoint.pt").open("rb"), "sha256").hexdigest() == ref["sha"]
    engine = Engine()
    ds = dataset()
    val = list(ds.indices)
    assert not set(ids) & set(val)
    images, _, idx = load(base / "val.pt", "cpu")
    assert idx == val
    x = torch.stack([ds.dataset[int(i)][0] for i in ids[40000:] + val])
    x = torch.cat([x, x[5000:].flip(-1), images.flatten(0, 1)]).cuda()
    assert len(x) == 25000
    h0 = ref["dense"]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        starts = [engine.start(b) for b in x.split(500)]
    print("cached", len(starts), flush=True)
    for case in cases:
        f = dest / f"{case}.pt"
        if f.exists():
            continue
        pooled = []
        patches = []
        signals = []
        for j, (h, r) in enumerate(starts):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z, hist = engine.run(h, r, case)
            z = z.bfloat16().float()
            if j < 20:
                cls = z[:, 0]
                mean = z[:, 1:].mean(1)
                pooled.append(torch.stack([cls, mean, (cls + mean) / 2]))
            if 10 <= j < 30:
                patches.append(z[:, 1:].bfloat16())
            if j >= 30:
                signals.append((z[:, 1:] @ h0["w"][3] + h0["b"][3]).squeeze(-1))
        flip = torch.cat([spatial(a.float(), b.float()) for a, b in zip(patches[:10], patches[10:], strict=True)], -1)
        info = dict(z=torch.cat(pooled, 1), flip=flip, scores=torch.cat(signals))
        assert all(t.isfinite().all() for t in info.values())
        torch.save({k: v.cpu() for k, v in info.items()}, f.with_suffix(".tmp"))
        f.with_suffix(".tmp").replace(f)
        print(case, round(flip[0].mean().item() * 100, 2), flush=True)


if __name__ == "__main__":
    main()
