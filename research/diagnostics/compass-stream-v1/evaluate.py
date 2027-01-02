"""Matched independent exit probes, fixed full-depth head and mirrored retrieval."""

import csv
import sys
from pathlib import Path

import torch
from common import dataset, ids, load, pool, root
from models import build
from probe import fit, spatial


dest = Path(__file__).parent


def trace(m, x, idx=None):
    with torch.autocast("cuda", torch.bfloat16):
        outs = m.forward_iterations(x, patch_indices=idx)
    return torch.stack([torch.cat([v.dense_features[:, :1], v.visual_tokens], 1).bfloat16() for v in outs])


def vectors(z):
    return torch.cat((pool(z), z[:, :, 1:].float().mean(2), z[:, :, 0].float()), 0)


@torch.no_grad()
def evaluate(arm):
    torch.manual_seed(137)
    m = build(arm, True).cuda().eval().requires_grad_(False)
    ds = dataset()
    val = list(ds.indices)
    assert not set(ids) & set(val) and len(ids) == 45000 and len(val) == 5000

    def batch(ii):
        return torch.stack([ds.dataset[int(i)][0] for i in ii]).cuda()

    y = load(root / "labels.pt")
    tx = torch.cat([vectors(trace(m, batch(ids[i : i + 500]))) for i in range(0, 40000, 500)], 1)
    u, w = fit(tx, y[:40000])
    assert w.isfinite().all()
    print(arm, "fit", flush=True)
    outputs = []
    sp = []
    torch.manual_seed(538)
    for start in range(0, 5000, 250):
        x = batch(val[start : start + 250])
        z = trace(m, x)
        flip = trace(m, x.flip(-1))
        outputs.append(vectors(z))
        sp.append(torch.stack([spatial(i[:, 1:], j[:, 1:]) for i, j in zip(z, flip, strict=True)]))
        if start == 0:
            with torch.autocast("cuda", torch.bfloat16):
                for i in range(4):
                    single = m(x, iterations=i + 1)
                    torch.testing.assert_close(z[i, :, 1:], single.visual_tokens.bfloat16(), atol=0.01, rtol=0.01)
    v = torch.cat(outputs, 1)
    preds = ((v - u) @ w).argmax(-1)
    fixed = ((v[:4] - u[3]) @ w[3]).argmax(-1)
    acc = (preds == y[45000:]).float().mean(1) * 100
    fx = (fixed == y[45000:]).float().mean(1) * 100
    raw = torch.cat(sp, 2)
    mirror = raw.mean(2)
    records = []
    for i in range(4):
        records.append(
            dict(
                arm=arm,
                exit=i + 1,
                combined=acc[i].item(),
                visual=acc[4 + i].item(),
                cls=acc[8 + i].item(),
                fixed=fx[i].item(),
                mirror=100 * mirror[i, 0].item(),
                margin=mirror[i, 1].item(),
            )
        )
    print(records[-1], flush=True)
    with (dest / f"{arm}.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    torch.save(dict(preds=preds.cpu(), u=u.cpu(), w=w.cpu(), y=y[45000:].cpu(), spatial=raw.cpu()), dest / f"{arm}.pt")


for arm in sys.argv[2:]:
    evaluate(arm)
