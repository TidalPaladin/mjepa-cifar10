"""Fit a single ridge head per checkpoint. Use independent probes only as diagnostics."""

import csv
import hashlib
import sys
from pathlib import Path

import torch
from common import dataset, ids, load, pool, root, trace
from prefix_engine import Engine
from probe import fit, spatial
from routes import measure
from schedule import budget

import scripts.pretrain  # noqa: F401


paths = "1 12 13 14 123 124 134 1234 12334 123334 12344 123444 12-750 123-750 124-750 1234-750 1234-500".split()
dest = Path(__file__).resolve().parent


@torch.no_grad()
def evaluate(k):
    p = (
        Path("logs/research")
        / {"d": "compass-loop-v1/runs/pretrain-d-fixed-seed0", "j": "compass-loop-v3/runs/pretrain-j-norms-seed0"}.get(
            k, f"prefix-moe-v1/runs/pretrain-{k}-seed0"
        )
        / "checkpoint.pt"
    )
    engine = Engine(p)
    ds = dataset()
    val = list(ds.indices)
    assert len(set(ids)) == 45000 and not set(ids) & set(val)

    def batch(ii):
        return torch.stack([ds.dataset[int(i)][0] for i in ii]).cuda()

    if k.startswith("m"):
        measure(engine.m, p, k, val, batch)
    tx = []
    vis = []
    cls = []
    for i in range(0, 40000, 500):
        x = batch(ids[i : i + 500])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = trace(engine.m, x)
        z = z.bfloat16()
        tx.append(pool(z))
        vis.append(z[:, :, 1:].float().mean(2))
        cls.append(z[:, :, 0].float())
    train = torch.cat(tx, 1)
    assert train.isfinite().all()
    gen = torch.Generator().manual_seed(137)
    slots = (torch.arange(40000) % 3)[torch.randperm(40000, generator=gen)]
    src = train[slots, torch.arange(40000)]
    target = train[3]

    def align(a, b):
        x = a.double()
        u = x.mean(0)
        x = x - u
        delta = (b - a).double()
        v = delta.mean(0)
        cov = x.T @ x
        eye = torch.eye(384, device=x.device)
        beta = torch.linalg.solve(cov + 0.01 * cov.diagonal().mean() * eye, x.T @ (delta - v))
        return (eye + beta).float(), (v - u @ beta).float()

    proj, bias = align(src, target)
    assert proj.isfinite().all() and bias.isfinite().all()
    torch.save(dict(proj=proj, bias=bias, slots=slots), dest / f"{k}-unlabeled.pt")
    # Load labels only after locking the feature map.
    y = load(root / "labels.pt")
    u, w = fit(train, y[:40000])
    vu, vw = fit(torch.cat(vis, 1), y[:40000])
    cu, cw = fit(torch.cat(cls, 1), y[:40000])
    gen.manual_seed(137)
    torch.randperm(40000, generator=gen)
    mix = torch.arange(4).repeat(10000)[torch.randperm(40000, generator=gen)]
    mu, mw = fit(train[mix, torch.arange(40000)][None], y[:40000])

    def classify(x):
        return ((x - u[-1]) @ w[-1]).argmax(1)

    def mapped(x, path):
        return x if path == "1234" else x @ proj + bias

    print("fit", k, flush=True)
    starts = []
    for i in range(0, 5000, 500):
        x = batch(val[i : i + 500])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            starts.append(engine.start(torch.cat((x, x.flip(-1)))))
            if i == 0:
                ref = trace(engine.m, torch.cat((x, x.flip(-1))))
                for j, case in enumerate(("1", "12", "123", "1234")):
                    z, _ = engine.run(*starts[0], case)
                    torch.testing.assert_close(z, ref[j], atol=0.03, rtol=0.03)
    records = []
    preds = {}
    mixed = {}
    aligned = {}
    for path in paths:
        out = []
        vout = []
        cout = []
        flip = []
        for h, r in starts:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z, _ = engine.run(h, r, path)
            z = z.bfloat16().float()
            assert torch.isfinite(z).all()
            out.append(pool(z[:500]))
            vout.append(z[:500, 1:].mean(1))
            cout.append(z[:500, 0])
            flip.append(spatial(z[:500, 1:], z[500:, 1:]))
        x = torch.cat(out)
        scores = (x - u[-1]) @ w[-1]
        assert scores.isfinite().all()
        preds[path] = scores.argmax(1)

        def acc(a):
            return round((a == y[45000:]).double().mean().item() * 100, 4)

        mixed[path] = ((x - mu[0]) @ mw[0]).argmax(1)
        aligned[path] = classify(mapped(x, path))
        if path == "1234":
            assert torch.equal(preds[path], aligned[path])
        spec = visual = cls_acc = ""
        if path in ("1", "12", "123", "1234"):
            i = len(path) - 1
            visual = acc(((torch.cat(vout) - vu[i]) @ vw[i]).argmax(1))
            cls_acc = acc(((torch.cat(cout) - cu[i]) @ cw[i]).argmax(1))
            spec = acc(((x - u[i]) @ w[i]).argmax(1))
        mirror, margin = torch.cat(flip, 1).mean(1).tolist()
        records.append(
            dict(
                arm=k,
                path=path,
                visits=len(path.split("-")[0]),
                tokens=sum(budget(path, 64)) + 64,
                fixed=acc(preds[path]),
                mixed=acc(mixed[path]),
                aligned=acc(aligned[path]),
                specific=spec,
                visual=visual,
                cls=cls_acc,
                visual_fixed=acc(((torch.cat(vout) - vu[-1]) @ vw[-1]).argmax(1)),
                mirror=100 * mirror,
                margin=margin,
            )
        )
    with (dest / f"{k}.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    with p.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    torch.save(
        dict(preds=preds, mixed=mixed, aligned=aligned, mu=mu, mw=mw, y=y[45000:], sha=sha, u=u, w=w), dest / f"{k}.pt"
    )
    print(k, [r["fixed"] for r in records], flush=True)


if __name__ == "__main__":
    evaluate(sys.argv[2])
