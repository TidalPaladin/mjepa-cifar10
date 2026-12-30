import json

import torch
import torch.nn.functional as F
from common import dataset, ids, load, name, pool, root
from policy import adapt, score


budgets = [1.5, 2, 2.29, 2.5, 3, 3.08, 3.5]


def gates(s, t):
    return (s > t).long().cumprod(0).sum(0)


def threshold(s, b):
    lo, hi = s.min().item() - 1, s.max().item() + 1
    for _ in range(35):
        mid = (lo + hi) / 2
        if gates(s, mid).float().mean() + 1 > b:
            lo = mid
        else:
            hi = mid
    return hi


def fit(x, y):
    x = x.double()
    u = x.mean(1, keepdim=True)
    x = x - u
    c = x.mT @ x
    w = torch.linalg.solve(
        c + 0.01 * c.diagonal(dim1=-1, dim2=-2).mean(1)[:, None, None] * torch.eye(x.shape[-1], device="cuda"),
        x.mT @ F.one_hot(y, 10).double(),
    )
    return u.float(), w.float()


def spatial(a, b):
    a = F.normalize(a.float(), dim=-1)
    b = F.normalize(b.float(), dim=-1)
    mirror = torch.arange(64, device="cuda").reshape(8, 8).flip(1).flatten()
    return torch.stack(
        [
            ((a @ b.mT).argmax(-1) == mirror).float().mean(-1),
            (a * (b[:, mirror] - b.roll(1, 0)[:, mirror])).sum(-1).mean(-1),
        ]
    )


@torch.inference_mode()
def main():
    heads, scale = load(root / "weights.pt")
    parts = []
    scores = []
    space = []
    for i in range(100):
        z = load(root / f"cache-{i:02}.pt").float()
        parts.append(torch.stack([z[:, :, 0], z[:, :, 1:].mean(2), pool(z)]))
        if i >= 80:
            scores.append(torch.stack([score("I", x, None, None, q, scale)[0] for x, q in zip(z, heads)]))
        if i >= 90:
            flip = load(root / f"flip-{i}.pt").float()
            raw = torch.stack([spatial(x[:, 1:], y[:, 1:]) for x, y in zip(z, flip)])
            mapped = torch.stack(
                [spatial(adapt(x, q)[:, 1:], adapt(y, q)[:, 1:]) for x, y, q in zip(z, flip, heads + [None])]
            )
            space.append(torch.stack([raw, mapped]))
    x = torch.cat(parts, 2)
    s = torch.cat(scores, 1)
    cuts = {f"I{b}": threshold(s[:, :5000], b) for b in budgets}
    (root / "gate.json").write_text(json.dumps(cuts))
    torch.save(x.cpu(), root / "pooled.pt")
    ds = dataset()
    y = torch.tensor(ds.dataset.targets, device="cuda")[ids + list(ds.indices)]
    torch.save(y.cpu(), root / "labels.pt")
    params = [fit(a[:, :40000], y[:40000]) for a in x]
    logits = torch.stack([(a[:, 40000:] - u) @ w for a, (u, w) in zip(x, params)])
    temps = torch.logspace(-1, 2, 301, device="cuda")
    t = []
    for a in logits[0, :, :5000]:
        nll = -(a[None] * temps[:, None, None]).log_softmax(-1)[:, torch.arange(5000), y[40000:45000]].mean(-1)
        t.append(temps[nll.argmin()])
    t = torch.stack(t)
    sup = -(logits[0, :3] * t[:3, None, None]).softmax(-1).amax(-1)
    cuts.update({f"S{b}": threshold(sup[:, :5000], b) for b in budgets})
    torch.save((params, t, cuts), root / "heads.pt")
    sp = torch.cat(space, -1)
    val = logits[:, :, 5000:].argmax(-1)
    counts = {f"F{k + 1}": torch.full((5000,), k, device="cuda") for k in range(4)}
    counts.update({k: gates((s if k[0] == "I" else sup)[:, 5000:], v) for k, v in cuts.items()})
    rng = torch.Generator(device="cuda").manual_seed(17)
    items = {}
    evidence = {}
    for k, c in counts.items():
        idx = torch.arange(len(c), device="cuda")
        correct = val[:, c, idx] == y[-5000:]
        random_hits = torch.stack(
            [
                (val[2, c[torch.randperm(len(c), device="cuda", generator=rng)], idx] == y[-5000:]).float().mean()
                for _ in range(100)
            ]
        )
        dyn = sp[1, c, :, idx].clone()
        items[k] = dict(
            cls=correct[0].float().mean().item() * 100,
            mean=correct[1].float().mean().item() * 100,
            avg=correct[2].float().mean().item() * 100,
            random=random_hits.mean().item() * 100,
            loops=c.float().mean().item() + 1,
            hist=c.bincount(minlength=4).tolist(),
            raw_flip=sp[0, c, 0, idx].mean().item() * 100,
            adapt_flip=dyn[:, 0].mean().item() * 100,
            gap=dyn[:, 1].mean().item(),
        )
        evidence[k] = (c.cpu(), correct.cpu())
    torch.save(evidence, root / "evidence.pt")
    (root / "probe.json").write_text(json.dumps(items, indent=2))
    print(name, items["F4"], items["I2.29"], flush=True)


if __name__ == "__main__":
    main()
