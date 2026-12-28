"""All learning and budget selection operate exclusively on unlabeled feature caches."""

import json
from pathlib import Path

import torch
from policy import adapt, err, norm, predict, tail
from risk import proto_input, risk
from torch import nn
from torch.nn import functional as F


root = Path("/mnt/data/j-label-free-exits-v2")
source = root.with_name("j-label-free-exits-v1")
torch.manual_seed(0)
heads, _ = torch.load(source / "weights.pt", weights_only=True, map_location="cuda")


def batches(a, b):
    for i in range(a, b):
        yield torch.load(source / f"cache-{i:02}.pt", weights_only=True, map_location="cuda").float()


def neighbors(x):
    return torch.cat([(q @ bank.T).topk(20).indices for q in norm(x).split(512)])


def train(x, y, binary=False):
    net = nn.Sequential(nn.Linear(x.shape[-1], 64), nn.SiLU(), nn.Linear(64, 1)).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, fused=True)
    mu, sd = (0.0, 1.0) if binary else (y.mean(), y.std().clamp_min(1e-6))
    t = (y - mu) / sd
    loss_fn = F.binary_cross_entropy_with_logits if binary else F.mse_loss
    for _ in range(14):
        for j in torch.randperm(len(y), device="cuda").split(1024):
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(net(x[j]).flatten(), t[j])
            loss.backward()
            opt.step()
    assert torch.isfinite(loss)
    return [p.detach().T.contiguous() if p.ndim == 2 else p.detach() for p in net.parameters()] + [mu, sd]


bank = norm(torch.cat([b[3, :, 0].clone() for b in batches(0, 50)]))
centers = bank[torch.randperm(len(bank), device="cuda")[:64]]
for _ in range(15):
    assignments = (bank @ centers.T).argmax(1)
    centers = norm(F.one_hot(assignments, 64).float().T @ bank)
assert assignments.unique().numel() == 64
weights = dict(J=[], K=[], L=[], centers=centers)
raw = []
aligned = []
errors = []
patch = []
for b in batches(50, 80):
    a = [adapt(x, q) for x, q in zip(b[:3], heads)] + [b[3]]
    raw.append(b[:3, :, 0].clone())
    aligned.append(torch.stack([y[:, 0] for y in a]))
    errors.append(
        torch.stack(
            [0.5 * (err(y[:, 0], a[-1][:, 0]) + err(y[:, 1:], a[-1][:, 1:]).mean(1)) for y in a[:3]]
            + [torch.zeros(len(a[-1]), device="cuda")]
        )
    )
    patch.append(tail(predict(b[1, :, 1:], heads[1]["p"]).squeeze(-1)))
raw = torch.cat(raw, 1)
aligned = torch.cat(aligned, 1)
errors = torch.cat(errors, 1)
reference = neighbors(aligned[3])
final = (norm(aligned[3]) @ centers.T).argmax(1)
for i, x in enumerate(raw):
    current = neighbors(aligned[i])
    lost = 1 - (current[:, :, None] == reference[:, None, :]).any(-1).float().mean(1)
    change = ((norm(aligned[i]) @ centers.T).argmax(1) != final).float()
    gain = errors[i] - errors[i + 1]
    features = proto_input(x, aligned[i], centers)
    weights["J"].append(train(x, gain))
    weights["K"].append(train(x, lost))
    weights["L"].append(train(features, change, True))
    if i == 1:
        weights["sem"] = predict(features, weights["L"][i]).sigmoid().mean()
        weights["patch"] = torch.cat(patch).mean()
    print("targets", i, gain.mean().item(), lost.mean().item(), change.mean().item(), flush=True)
scores = {k: [] for k in "JKLM"}
for b in batches(80, 90):
    a = [adapt(x, q) for x, q in zip(b[:3], heads)]
    for k in scores:
        scores[k].append(torch.stack([risk(k, b[i], a[i], i, heads[i], weights) for i in range(3)]))
thresholds = {}
for k, blocks in scores.items():
    s = torch.cat(blocks, 1)
    assert s.shape == (3, 5000) and torch.isfinite(s).all()
    for budget in [2.29, 3.08, 3.5]:
        lo, hi = s.min().item() - 1, s.max().item() + 1
        for _ in range(36):
            t = (lo + hi) / 2
            counts = 1 + (s > t).int().cumprod(0).sum(0)
            if counts.float().mean() > budget:
                lo = t
            else:
                hi = t
        thresholds[k + str(budget)] = hi
        print(k, budget, hi, counts.float().mean().item(), counts.bincount().tolist(), flush=True)
torch.save(weights, root / "weights.pt")
(root / "thresholds.json").write_text(json.dumps(thresholds, indent=2))
