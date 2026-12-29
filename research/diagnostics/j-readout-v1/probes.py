"""After the lock, fit evaluation-only ridge probes. Never pass them to the router."""

import json

import torch
from cache import dataset, model
from readout import root, shard, source
from run import load
from torch.nn import functional as F


def ridge(x, y):
    mu = x.mean(0)
    a = (x - mu).double()
    cov = a.T @ a / len(x)
    w = torch.linalg.solve(
        cov + torch.eye(384, device="cuda") * 0.01 * cov.diagonal().mean(), a.T @ F.one_hot(y, 10).double() / len(x)
    )
    return mu, w


@torch.inference_mode()
def main():
    mods, args = load()
    val = dataset()
    ids = json.loads((source / "indices.json").read_text())
    assert len(set(ids)) == 45000 and not set(ids) & set(val.indices)
    labels = torch.tensor(val.dataset.targets, device="cuda")[ids]
    split = torch.load("/mnt/data/j-exits/probes/heads.pt", map_location="cpu", weights_only=True)["fit"]
    order = {idx: i for i, idx in enumerate(ids)}
    train = [order[j] for j in split]
    assert len(set(train)) == 40000
    chunks = []
    for j in range(90):
        z = shard(j).float()
        chunks.append(torch.stack([z[:, :, 0], z[:, :, 1:].mean(2)]))
    a, b = torch.cat(chunks, 2)
    heads = {}
    for i in range(4):
        for kind in "RLCP" if i < 3 else "R":
            if kind == "L":
                q = args[0][i]
                x = a[i] + a[i] @ q["map"] + q["bc"]
            elif kind == "C":
                x = mods["C"][i](a[i])
            elif kind == "P":
                x = mods["P"][i](torch.cat((a[i], b[i]), 1))
            else:
                x = a[i]
            heads[kind + str(i)] = ridge(x[train], labels[train])
    heads["cls"] = ridge(a[3], labels)
    heads["visual"] = ridge(b[3], labels)
    torch.save(heads, root / "probes.pt")
    del chunks, a, b
    m = model()
    x, y = zip(*val)
    images = torch.stack(x).cuda()
    torch.save(torch.tensor(y), root / "validation-targets.pt")

    def collect(x):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return torch.stack([torch.cat([f.cls_tokens, f.visual_tokens], 1) for f in m.forward_iterations(x)]).float()

    for flip in range(2):
        out = torch.cat([collect(b.flip(-1) if flip else b) for b in images.split(512)], 1)
        assert out.shape == (4, 5000, 65, 384) and torch.isfinite(out).all()
        torch.save(out.cpu(), root / f"val{flip}.pt")
        del out
    print("Validation features saved", flush=True)


if __name__ == "__main__":
    main()
