"""Collect paired unlabeled token statistics, with no class or signal targets."""

import torch
from common import dataset, ids
from core import Encoder, apply, arm, ck, fitpaths, root, sha


class Moments:
    def __init__(self):
        self.n = 0
        self.xx = torch.zeros(384, 384, dtype=torch.double, device="cuda")
        self.xy = torch.zeros_like(self.xx)
        self.x = torch.zeros_like(self.xx[0])
        self.y = torch.zeros_like(self.x)

    def add(self, a, b):
        x = a.flatten(0, 1).float()
        y = b.flatten(0, 1).float() - x
        self.n += len(x)
        self.x += x.sum(0, dtype=torch.double)
        self.y += y.sum(0, dtype=torch.double)
        self.xx += x.T @ x
        self.xy += x.T @ y

    def solve(self, ranks):
        u, v = self.x / self.n, self.y / self.n
        c = self.xx - self.n * torch.outer(u, u)
        d = self.xy - self.n * torch.outer(u, v)
        c = c + 0.01 * c.diagonal().mean() * torch.eye(384, device="cuda")
        chol = torch.linalg.cholesky(c)
        rhs = torch.linalg.solve_triangular(chol, d, upper=False)
        full = torch.linalg.solve_triangular(chol.T, rhs, upper=True)
        torch.testing.assert_close(c @ full, d, rtol=1e-6, atol=1e-6)
        out = {0: (full.float(), None, (v - u @ full).float())}
        if ranks:
            left, s, right = torch.linalg.svd(rhs, full_matrices=False)
            for k in ranks:
                a = torch.linalg.solve_triangular(chol.T, left[:, :k] * s[:k], upper=True)
                b = right[:k].contiguous()
                out[k] = (a.float().contiguous(), b.float(), (v - u @ a @ b).float())
        for op in out.values():
            torch.testing.assert_close(apply(u.float(), op), (u + v).float(), atol=2e-5, rtol=2e-5)
        return out


@torch.no_grad()
def main():
    ds = dataset()
    assert not set(ds.indices) & set(ids)
    e = Encoder(ck)
    order = torch.tensor(ids[:40000])[torch.randperm(40000, generator=torch.Generator().manual_seed(137))]
    global_m, visual, cls = Moments(), Moments(), Moments()
    for path, ii in zip(fitpaths, order.split(10000), strict=True):
        for i, chunk in enumerate(ii.split(500)):
            x = torch.stack([ds.dataset[int(t)][0] for t in chunk]).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h, r = e.start(x)
                y, _ = e.run(h, r, "1234")
                z, _ = e.run(h, r, path, check=i == 0)
                if i == 0:
                    ref = e.m(x)
                    torch.testing.assert_close(y[:, 8:], ref.visual_tokens)
                    torch.testing.assert_close(y[:, :1], ref.cls_tokens)
            z, y = z.bfloat16(), y.bfloat16()
            global_m.add(z[:, :8], y[:, :8])
            visual.add(z[:, 8:], y[:, 8:])
            cls.add(z[:, :1], y[:, :1])
        print(path, visual.n)
    assert (cls.n, global_m.n, visual.n) == (40000, 320000, 2560000)
    ranks = [16, 32, 64, 128]
    g, v = global_m.solve(ranks), visual.solve(ranks)
    maps = {"split": (g[0], v[0]), "cls": (cls.solve([])[0], v[0])}
    for k in ranks:
        maps[f"r{k}"] = (g[k], v[k])
    shared = Moments()
    for key in vars(shared):
        setattr(shared, key, getattr(global_m, key) + getattr(visual, key))
    maps["shared"] = shared.solve([])[0]
    torch.save(dict(maps=maps, sha=sha, order=order, paths=fitpaths), root / f"{arm}-maps.pt")
    print("locked", arm, sha)


if __name__ == "__main__":
    main()
