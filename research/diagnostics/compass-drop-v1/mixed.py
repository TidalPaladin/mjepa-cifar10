"""Secondary diagnostic with one shared head and one embedding per training image."""

import csv
import sys
from pathlib import Path

import torch
from common import dataset, ids, load, model, pool, root, trace
from probe import fit


dest = Path(__file__).resolve().parent


@torch.no_grad()
def evaluate(k):
    p = (
        Path("logs/research")
        / ("compass-drop-v1-mixed" if k in ("e", "f") else "compass-drop-v1")
        / "runs"
        / f"pretrain-{k}-seed0"
        / "checkpoint.pt"
    )
    m = model()
    m.load_state_dict(torch.load(p, weights_only=True, map_location="cpu", mmap=True)["teacher"])
    ds = dataset()
    y = load(root / "labels.pt")
    indices = ids[:40000] + list(ds.indices)
    features = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(indices), 500):
            x = torch.stack([ds.dataset[int(t)][0] for t in indices[i : i + 500]]).cuda()
            features.append(pool(trace(m, x).bfloat16()))
    x = torch.cat(features, 1)
    train, val = x[:, :40000], x[:, 40000:]
    g = torch.Generator().manual_seed(137)
    rows = []
    saved = {}
    for name, slots in [("ends", [0, 3]), ("all", [0, 1, 2, 3]), ("late", [2, 3]), ("native", [3])]:
        choice = torch.tensor(slots).repeat(40000 // len(slots))[torch.randperm(40000, generator=g)]
        u, w = fit(train[choice, torch.arange(40000)][None], y[:40000])
        pred = ((val - u) @ w).argmax(-1)
        acc = (pred == y[45000:]).double().mean(-1) * 100
        if name == "native":
            ref = load(dest / f"{k}.pt")
            for j, path in enumerate(["1", "12", "123", "1234"]):
                assert (pred[j] != ref["preds"][path]).float().mean() < 0.003
        saved[name] = dict(u=u, w=w, pred=pred)
        rows.append(dict(arm=k, readout=name, **{str(i + 1): round(v, 2) for i, v in enumerate(acc.tolist())}))
    torch.save(saved, dest / f"{k}-mixed.pt")
    with (dest / f"{k}-mixed.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(rows, flush=True)


for k in sys.argv[2:]:
    evaluate(k)
