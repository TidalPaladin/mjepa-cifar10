"""Fit a single ridge head per checkpoint. Use independent probes only as diagnostics."""

import csv
import hashlib
import sys
from pathlib import Path

import torch
from common import dataset, ids, load, pool, root, trace
from probe import fit, spatial
from routed import Engine
from schedule import budget


paths = "1 12 13 14 123 124 134 1234 12334 123334 12344 123444 12-750 123-750 124-750 1234-750 1234-500".split()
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
    if k == "j":
        p = Path("logs/research/compass-loop-v3/runs/pretrain-j-norms-seed0/checkpoint.pt")
    engine = Engine(p)
    ds = dataset()
    val = list(ds.indices)
    assert len(set(ids)) == 45000 and not set(ids) & set(val)
    y = load(root / "labels.pt")

    def batch(ii):
        x, t = zip(*(ds.dataset[int(i)] for i in ii))
        return torch.stack(x).cuda(), torch.tensor(t, device="cuda")

    tx = []
    for i in range(0, 40000, 500):
        x, t = batch(ids[i : i + 500])
        assert torch.equal(t, y[i : i + 500])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = trace(engine.m, x)
        tx.append(pool(z.bfloat16()))
    u, w = fit(torch.cat(tx, 1), y[:40000])
    print("fit", k, flush=True)
    starts = []
    for i in range(0, 5000, 500):
        x, t = batch(val[i : i + 500])
        assert torch.equal(t, y[45000 + i : 45500 + i])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            starts.append(engine.start(torch.cat((x, x.flip(-1)))))
            if i == 0:
                ref = trace(engine.m, x)
                for j, case in enumerate(("1", "12", "123", "1234")):
                    z, _ = engine.run(*starts[0], case)
                    torch.testing.assert_close(z[:500], ref[j], atol=0.03, rtol=0.03)
    records = []
    preds = {}
    for path in paths:
        out = []
        flip = []
        for h, r in starts:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z, _ = engine.run(h, r, path)
            z = z.bfloat16().float()
            assert torch.isfinite(z).all()
            out.append(pool(z[:500]))
            flip.append(spatial(z[:500, 1:], z[500:, 1:]))
        x = torch.cat(out)
        scores = (x - u[-1]) @ w[-1]
        assert scores.isfinite().all()
        preds[path] = scores.argmax(1)

        def acc(a):
            return round((a == y[45000:]).double().mean().item() * 100, 4)

        spec = ""
        if path in ("1", "12", "123", "1234"):
            i = len(path) - 1
            spec = acc(((x - u[i]) @ w[i]).argmax(1))
        mirror, margin = torch.cat(flip, 1).mean(1).tolist()
        records.append(
            dict(
                arm=k,
                path=path,
                visits=len(path.split("-")[0]),
                tokens=sum(budget(path, 64)) + 64,
                fixed=acc(preds[path]),
                specific=spec,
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
    torch.save(dict(preds=preds, y=y[45000:], sha=sha, u=u, w=w), dest / f"{k}.pt")
    print(k, [r["fixed"] for r in records], flush=True)


if __name__ == "__main__":
    evaluate(sys.argv[2])
