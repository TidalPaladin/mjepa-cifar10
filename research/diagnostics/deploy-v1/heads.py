import json

import torch
import torch.nn.functional as F
from common import load, name, root
from torch import nn


def linear(x, y):
    u = x.mean(1, keepdim=True)
    v = y.mean(1, keepdim=True)
    x = x - u
    c = x.mT @ x
    w = torch.linalg.solve(
        c + 0.01 * c.diagonal(dim1=-1, dim2=-2).mean(1)[:, None, None] * torch.eye(384, device="cuda"), x.mT @ (y - v)
    )
    return w, v - u @ w


class Adapter(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.h = h
        if h == 2:
            self.g = nn.Parameter(torch.ones(4, 1, 384))
            self.b = nn.Parameter(torch.zeros(4, 1, 384))
        if h == 3:
            self.w = nn.Parameter(torch.zeros(3, 384, 384), requires_grad=False)
            self.b = nn.Parameter(torch.zeros(3, 1, 384), requires_grad=False)
        if h >= 4:
            self.a = nn.Parameter(torch.randn(3, 384, 64) / 384**0.5)
            self.w = nn.Parameter(torch.zeros(3, 64, 384))
            self.b = nn.Parameter(torch.zeros(3, 1, 384))

    def forward(self, x):
        if self.h < 2:
            return x
        if self.h == 2:
            return F.layer_norm(x, (384,)) * self.g + self.b
        y = x[:3] if self.h == 3 else F.silu(x[:3] @ self.a)
        return torch.cat([x[:3] + y @ self.w + self.b, x[3:]])


def prepare(unl, h):
    a = Adapter(h).cuda()
    if h == 3:
        w, b = linear(unl[:3], unl[3:] - unl[:3])
        a.w.copy_(w)
        a.b.copy_(b)
    if h == 4:
        opt = torch.optim.AdamW(a.parameters(), lr=0.002, fused=True)
        for _ in range(12):
            for ii in torch.randperm(unl.size(1), device="cuda").split(1024):
                z = unl[:, ii]
                loss = (a(z)[:3] - z[3:]).square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        a.requires_grad_(False)
    return a


class Head(nn.Module):
    def __init__(self, adapter, h, out, d):
        super().__init__()
        self.adapter = adapter
        self.w = nn.Parameter(torch.zeros(4 if h == 0 else 1, d, out))
        self.b = nn.Parameter(torch.zeros(self.w.shape[0], 1, out))

    def forward(self, x):
        return self.adapter(x) @ self.w + self.b


def train(x, y, h, a, epochs=20, bs=1024):
    torch.manual_seed(33)
    multi = y.ndim == 1
    net = Head(a, h, 10 if multi else 1, x.shape[-1]).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01, fused=True)
    for k in range(epochs):
        opt.param_groups[0]["lr"] = 0.003 * (0.05 + 0.95 * (1 - k / epochs))
        for ii in torch.randperm(len(y), device="cuda").split(bs):
            batch = x[:, ii].float()
            logits = net(batch.flatten(1, -2))
            if multi:
                loss = F.cross_entropy(logits.flatten(0, 1), y[ii].repeat(len(logits)))
            else:
                target = y[ii].reshape(1, -1).expand(len(logits), -1)
                loss = F.binary_cross_entropy_with_logits(
                    logits[..., 0], target, pos_weight=target.new_tensor(12.0 if y.size(1) > 1 else 1.0)
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    assert torch.isfinite(loss)
    return net.eval().requires_grad_(False)


def main():
    x = load(root / "pooled.pt")[2]
    y = load(root / "labels.pt")
    results = {}
    ev = load(root / "evidence.pt")
    idx = torch.arange(5000, device="cuda")
    for h in range(6):
        torch.manual_seed(17)
        a = prepare(x[:, :25000], h)
        net = train(x[:, :40000], y[:40000], h, a)
        logits = net(x[:, 45000:])
        correct = logits.argmax(-1) == y[45000:]
        acc = correct.float().mean(-1) * 100
        transferred = F.linear(x[:, 45000:], net.w[-1].T, net.b[-1, 0]).argmax(-1)
        results[h] = dict(
            acc=acc.tolist(),
            params=sum(p.numel() for p in net.parameters()),
            I=correct[ev["I2.29"][0], idx].float().mean().item() * 100,
            S=correct[ev["S2.29"][0], idx].float().mean().item() * 100,
            unchanged=((transferred == y[45000:]).float().mean(-1) * 100).tolist(),
        )
        torch.save((net.state_dict(), logits.cpu()), root / f"global{h}.pt")
        print(name, h, results[h], flush=True)
    (root / "global.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
