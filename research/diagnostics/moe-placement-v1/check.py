import sys

import torch
from models import build

from mjepa_cifar10.prefix_moe import PrefixExperts


torch.manual_seed(17)
arm = sys.argv[1]
m = build(arm)
assert sum(p.numel() for n, p in m.named_parameters() if not n.startswith("heads.")) == 42618624
m = m.cuda()
x = torch.randn(8, 3, 32, 32, device="cuda")
banks = [b for b in m.modules() if isinstance(b, PrefixExperts)]
with torch.autocast("cuda", torch.bfloat16):
    y = m(x, mask=m.create_mask(x, 0.5, 2, True)).dense_features
    (y.float().square().mean() + 0.01 * torch.stack([b.balance for b in banks]).mean()).backward()
    for b in banks:
        assert all(p.grad is not None and p.grad.isfinite().all() for p in b.parameters())
        print(arm, b.metrics(), flush=True)
for name, p in m.iteration_params.named_parameters():
    assert p.grad is not None and p.grad.isfinite().all() and p.grad.norm() > 0, name
m.zero_grad(set_to_none=True)
m.eval().requires_grad_(False).bfloat16()
x = x.bfloat16()
with torch.no_grad():
    ref = m(x).dense_features
    for b in banks:
        b.fast = False
    slow = m(x).dense_features
    for b in banks:
        b.fast = True

    def compare(a):
        err = ((ref - a).float().norm() / ref.float().norm()).item()
        print("relative error", err, flush=True)
        assert err < 0.06

    compare(slow)
    compare(torch.compile(m, backend="eager", fullgraph=True)(x).dense_features)
    ep = torch.export.export(m, (x,), strict=True)
    torch.export.save(ep, sys.argv[2] + "/" + arm + ".pt2")
    compare(torch.export.load(sys.argv[2] + "/" + arm + ".pt2").module()(x).dense_features)
    print("pass", flush=True)
