"""Label-bearing evaluation only, after all projections and routes are locked."""

import json

import torch
from cache import dataset
from fit import features
from maps import methods, old, out, project
from readout import pooled, source
from torch.nn import functional as F


def load(path):
    return torch.load(path, weights_only=True, map_location="cuda")


def probe(x, y):
    x = x.double()
    mu = x.mean(0)
    a = x - mu
    cov = a.T @ a
    return mu, torch.linalg.solve(
        cov + 0.01 * cov.diag().mean() * torch.eye(len(cov), device=x.device), a.T @ F.one_hot(y, 10).double()
    )


@torch.inference_mode()
def main():
    ids = json.loads((source / "indices.json").read_text())
    val = dataset()
    assert len(set(ids)) == 45000 and not set(ids) & set(val.indices)
    split = load("/mnt/data/j-exits/probes/heads.pt")["fit"]
    order = {idx: i for i, idx in enumerate(ids)}
    train = [order[j] for j in split]
    labels = torch.tensor(val.dataset.targets, device="cuda")[split]
    targets = load(old / "validation-targets.pt")
    assert torch.equal(targets, torch.tensor(val.dataset.targets, device="cuda")[list(val.indices)])
    trainx = torch.cat((load(out / "train-unlabeled.pt"), features(50, 90)), 1)[:, train]
    testx = torch.stack([pooled(z) for z in load(old / "val0.pt")])
    counts = load(old / "counts.pt")
    w = load(out / "weights.pt")
    mu0, w0 = load(old / "probes.pt")["cls"]

    def hit(x, mu, w):
        return (((x.double() - mu) @ w).argmax(-1) == targets).float() * 100

    result = {}
    heads = {}
    for k in methods:
        vals = []
        for i in range(4):
            a = project(trainx[i], i, k, w)
            x = project(testx[i], i, k, w)
            assert x.shape == (5000, 768 if k == "concat" else 384)
            mu, beta = probe(a, labels)
            heads[k, i] = (mu.cpu(), beta.cpu())
            fitted = hit(x, mu, beta)
            fixed = hit(x, mu0, w0) if k in ("cls", "mean", "average", "rotate", "ridge", "rank64") else None
            vals.append((fitted, fixed))
        for key in ["F1", "F2", "F3", "F4", *[t for t in counts if t != "A" and not t.endswith("flip")]]:
            c = counts[key] - 1 if key[0] != "F" else torch.full_like(targets, int(key[1]) - 1)
            result[key, k] = {}
            for j, name in enumerate(("accuracy", "unchanged")):
                if vals[0][j] is None:
                    continue
                hits = torch.stack([v[j] for v in vals])[c, torch.arange(len(c), device=c.device)]
                result[key, k][name] = hits.cpu()
        print(
            k,
            *[round(float(result[t, k]["accuracy"].mean()), 2) for t in ("F1", "F2", "F3", "F4", "I2.29", "S2.29")],
            flush=True,
        )
    ref = load(old / "control-paired.pt")
    for key in ("I2.29", "S2.29", "full"):
        assert torch.equal(result["F4" if key == "full" else key, "concat"]["accuracy"], ref[key].cpu())
    torch.save(heads, out / "evaluation-heads.pt")
    torch.save(result, out / "paired.pt")


if __name__ == "__main__":
    main()
