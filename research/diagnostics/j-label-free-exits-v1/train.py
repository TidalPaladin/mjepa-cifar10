"""Fit using only cached features. No labels, classifier outputs or validation inputs."""

import json
from pathlib import Path

import torch
from policy import adapt, entropy, err, local, norm, score, tail
from torch import nn
from torch.nn import functional as F


root = Path("/mnt/data/j-label-free-exits-v1")
torch.manual_seed(0)
torch.set_float32_matmul_precision("highest")


def data(a, b):
    for i in range(a, b):
        yield torch.load(root / f"cache-{i:02}.pt", weights_only=True).cuda()


def flat(x):
    return torch.cat([x[:, 0], x[:, 1:].flatten(0, 1)])


def mapfit(x, t):
    a = x[:, 0].float()
    b = x[:, 1:].flatten(0, 1).float()
    u = t[:, 0].float() - a
    v = t[:, 1:].flatten(0, 1).float() - b

    def cov(x, y):
        return (x - x.mean(0)).T @ (y - y.mean(0)) / len(x)

    c = cov(a, a) + cov(b, b)
    w = torch.linalg.solve(c + torch.eye(384, device="cuda") * 0.01 * c.diag().mean(), cov(a, u) + cov(b, v))
    return dict(map=w, bc=u.mean(0) - a.mean(0) @ w, bp=v.mean(0) - b.mean(0) @ w)


def cluster(x):
    x = norm(x)
    centers = x[torch.randperm(len(x), device="cuda")[:64]]
    for _ in range(15):
        k = (x @ centers.T).argmax(1)
        centers = norm(F.one_hot(k, 64).float().T @ x)
    return centers


def learn(x, t, proto=False):
    if proto:
        net = nn.Linear(384, 64, device="cuda")
    else:
        mean = t.mean()
        std = t.std().clamp_min(1e-6)
        t = ((t - mean) / std).view(-1, 1)
        net = nn.Sequential(nn.Linear(384, 64), nn.SiLU(), nn.Linear(64, 1)).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, fused=True)
    for _ in range(14):
        for idx in torch.randperm(len(x), device="cuda").split(1024):
            out = net(x[idx])
            loss = F.cross_entropy(out, t[idx]) if proto else F.mse_loss(out, t[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    assert torch.isfinite(loss)
    params = [p.detach().T.contiguous() if p.ndim == 2 else p.detach() for p in net.parameters()]
    return params if proto else params + [mean, std]


# Uniform random patch subsamples for fitting. Spatial diagnostics use every patch.
def sample(z, n):
    idx = torch.rand(len(z[0]), 64, device="cuda").topk(n).indices + 1
    return torch.cat([z[:, :, :1], z[:, torch.arange(z.size(1), device="cuda")[:, None], idx]], 2)


z = torch.cat([sample(b, 4) for b in data(0, 50)], 1)
heads = [mapfit(x, z[3]) for x in z[:3]]
cc = cluster(z[3, :, 0])
cp = cluster(z[3, :, 1:].flatten(0, 1))
del z
z = torch.cat(list(data(50, 80)), 1)
t = z[3]
targets = []
for i, q in enumerate(heads):
    x = z[i]
    e = []
    r = []
    for a, b in zip(x.split(500), t.split(500)):
        y = adapt(a, q)
        e.append(err(y, b))
        r.append((local(y[:, 1:]) - local(b[:, 1:])).abs().mean(-1))
    e = torch.cat(e)
    r = torch.cat(r)
    h = e[:, 1:] + r
    idx = torch.rand(len(x), 64, device="cuda").topk(6).indices
    rows = torch.arange(len(x), device="cuda")[:, None]
    a = x[:, 0].float()
    b = x[:, 1:][rows, idx].flatten(0, 1).float()
    q["c"] = learn(a, e[:, 0])
    q["p"] = learn(b, e[:, 1:][rows, idx].flatten())
    q["h"] = learn(b, h[rows, idx].flatten())
    q["ic"] = learn(a, (norm(t[:, 0]) @ cc.T).argmax(1), True)
    q["ip"] = learn(b, (norm(t[:, 1:][rows, idx].flatten(0, 1)) @ cp.T).argmax(1), True)
    if i == 1:
        scales = dict(
            c=e[:, 0].mean(),
            p=tail(e[:, 1:]).mean(),
            h=tail(h).mean(),
            ic=entropy(a, q["ic"]).mean(),
            ip=tail(entropy(b.view(len(x), 6, -1), q["ip"])).mean(),
        )
    print(i, e.mean().item(), r.mean().item(), flush=True)
del z, x, t
thresholds = {}
stats = {}
for method in "BCDEFGHI":
    all_scores = []
    for batch in data(80, 90):
        prev = None
        scores = []
        for x, q in zip(batch[:3], heads):
            y = adapt(x, q) if method == "D" else None
            s, prev = score(method, x, y, prev, q, scales)
            if s is not None:
                scores.append(s)
        all_scores.append(torch.stack(scores))
    s = torch.cat(all_scores, 1)
    assert torch.isfinite(s).all()
    for budget in [2.29, 3.08, 3.5]:
        lo, hi = s.min().item() - 1, s.max().item() + 1
        for _ in range(32):
            mid = (lo + hi) / 2
            loops = 4 - len(s) + (s > mid).int().cumprod(0).sum(0)
            if loops.float().mean().item() > budget:
                lo = mid
            else:
                hi = mid
        thresholds[method + str(budget)] = hi
    print(method, s.mean(1).tolist(), flush=True)
torch.save((heads, scales), root / "weights.pt")
(root / "thresholds.json").write_text(json.dumps(thresholds, indent=2))
