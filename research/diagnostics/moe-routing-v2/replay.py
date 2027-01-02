"""Capture router outputs in the exported graph and compare exact decisions."""

import json
import sys
from pathlib import Path

import torch
from common import images
from models import build

from mjepa_cifar10.routing import ExpertChoice, ReuseViT


class Wrapped(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        self.banks = [m.get_block(i).mlp for i in ([4, 5] if isinstance(m, ReuseViT) else [3])]
        self.scores = []
        for bank in self.banks:
            bank.router.register_forward_hook(self.collect)

    def collect(self, module, args, out):
        self.scores.append(out)

    def forward(self, x):
        self.scores = []
        features = self.m(x).dense_features
        return (features, *self.scores)


def decisions(bank, s):
    p = s.float().softmax(-1)
    if isinstance(bank, ExpertChoice):
        _, idx = bank.select(p)
        t = torch.zeros(4, p.size(0) * p.size(1), device=p.device, dtype=torch.bool)
        return t.scatter_(1, idx.view(4, -1), True).T
    return p.argmax(-1).view(-1, 1)


@torch.no_grad()
def test(key):
    m = Wrapped(build(key, True).cuda().eval().requires_grad_(False).bfloat16())
    x = images()[:256].bfloat16()
    exported = torch.export.export(m, (x[:32],), strict=True).module()
    rows = []
    for z in x.split(32):
        a, *s = m(z)
        b, *t = exported(z)
        assert len(s) == len(t) == len(m.banks)
        row = [(a.float() - b.float()).square().sum(), a.float().square().sum()]
        for bank, u, v in zip(m.banks, s, t, strict=True):
            row.append((decisions(bank, u) != decisions(bank, v)).any(-1).float().mean())
        rows.append(torch.stack(row))
    a, b, *changes = torch.stack(rows).mean(0).tolist()
    result = dict(arm=key, images=len(x), relative_l2=(a / b) ** 0.5, changed=changes)
    print(result, flush=True)
    Path(__file__).with_name(key + "-export.json").write_text(json.dumps(result))


test(sys.argv[2])
