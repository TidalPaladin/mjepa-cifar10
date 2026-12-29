"""Only the first 50 training shards are used for projection fitting."""

import torch
from maps import out
from readout import pooled, shard


def pca(x, n):
    v = torch.linalg.eigh(x.T @ x)[1][:, -n:]
    torch.testing.assert_close(v.T @ v, torch.eye(n, device=x.device, dtype=x.dtype), atol=1e-9, rtol=1e-9)
    return v


def features(start, end):
    return torch.cat([torch.stack([pooled(z.float()) for z in shard(j)]) for j in range(start, end)], 1)


def main():
    data = features(0, 50)
    assert data.shape == (4, 25000, 768)
    torch.save(data.cpu(), out / "train-unlabeled.pt")
    allx = data.flatten(0, 1).double()
    mu = allx.mean(0)
    basis = pca(allx - mu, 384)
    weights = {k: [] for k in ("shared", "pca", "split", "rotate", "ridge", "rank64")}

    def save(k, *tensors):
        assert all(torch.isfinite(t).all() for t in tensors)
        weights[k].append(tuple(t.float().cpu() for t in tensors))

    save("shared", basis, -mu @ basis)
    target = data[-1, :, :384].double()
    for i, x in enumerate(data.double()):
        mu = x.mean(0)
        a = x - mu
        v = pca(a, 384)
        save("pca", v, -mu @ v)
        split = torch.block_diag(pca(a[:, :384], 192), pca(a[:, 384:], 192))
        save("split", split, -mu @ split)
        u, _, vt = torch.linalg.svd((a @ v).T @ (target - target.mean(0)), full_matrices=False)
        w = v @ u @ vt
        save("rotate", w, target.mean(0) - mu @ w)
        if i == 3:
            break
        cov = a.T @ a
        c = cov + torch.eye(768, device=x.device) * cov.diag().mean() * 0.01
        w = torch.linalg.solve(c, a.T @ (target - target.mean(0)))
        save("ridge", w, target.mean(0) - mu @ w)
        delta = target - x[:, :384]
        w = torch.linalg.solve(c, a.T @ (delta - delta.mean(0)))
        v = pca(a @ w, 64)
        save("rank64", w @ v, v.T, delta.mean(0) - mu @ (w @ v) @ v.T)
    torch.save(weights, out / "weights.pt")
    print({k: sum(t.numel() for row in rows for t in row) for k, rows in weights.items()})


if __name__ == "__main__":
    main()
