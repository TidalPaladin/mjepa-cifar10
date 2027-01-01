import torch
from age import cal, counts, delta, design, dest, previous
from common import dataset, ids, load
from core import Encoder, arm, ck, fitpaths, sha
from learn import Moments


@torch.no_grad()
def main():
    ds = dataset()
    e = Encoder(ck)
    base = load(previous / f"{arm}-maps.pt", "cpu")
    assert base["sha"] == sha
    order = base["order"]
    assert set(order.tolist()) == set(ids[:40000]) and not set(ids) & set(ds.indices)
    maps = {k: tuple(t.cuda() for t in base["maps"][k][1]) for k in ["r32", "r64"]}

    def start(ii):
        x = torch.stack([ds.dataset[int(i)][0] for i in ii]).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h, r = e.start(x)
            y = e.run(h, r, "1234")[0][:, 8:].bfloat16().float()
        return h, r, y

    def source(h, r, path):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z, hist = e.run(h, r, path)
        x = z[:, 8:].bfloat16().float()
        age = counts(x, hist)
        assert age.sum() == len(x) * x.shape[1] + sum(t.numel() for t in hist)
        for j, t in enumerate(hist, 2):
            assert (age.gather(1, t) >= j).all()
        return x, age, hist

    moments = {k: Moments() for k in (1, 2, 3)}
    for path, ii in zip(fitpaths, order.split(10000), strict=True):
        for chunk in ii.split(500):
            h, r, y = start(chunk)
            x, age, _ = source(h, r, path)
            for k, m in moments.items():
                mask = age == k
                if mask.any():
                    m.add(x[mask][None], y[mask][None])
        print(path, [m.n for m in moments.values()])
    for k, m in moments.items():
        maps[k] = m.solve([32])[32]
    stats = {
        k: [torch.zeros(8, 8, dtype=torch.double, device="cuda"), torch.zeros(8, dtype=torch.double, device="cuda")]
        for k in ["strength", "both"]
    }
    for chunk in torch.tensor(ids[40000:]).split(500):
        h, r, y = start(chunk)
        for path in cal:
            x, age, hist = source(h, r, path)
            f = design(age, hist).flatten(0, 1).double()
            for k, (xx, xy) in stats.items():
                d = delta(x, age, maps, k == "both")
                xx += f.T @ (f * d.square().sum(-1).reshape(-1, 1).double())
                xy += f.T @ (d * (y - x)).sum(-1).flatten().double()
    for k, (xx, xy) in stats.items():
        maps[k] = torch.linalg.solve(xx + 0.001 * xx.diag().mean() * torch.eye(8, device="cuda"), xy).float()
        assert maps[k].isfinite().all()
        print(k, maps[k].tolist())
    torch.save(dict(maps=maps, sha=sha, n=[m.n for m in moments.values()]), dest / f"{arm}-age.pt")


if __name__ == "__main__":
    main()
