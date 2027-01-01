import sys

import torch
import yaml

import scripts.pretrain  # noqa: F401
from mjepa_cifar10.prefix_moe import install


torch.manual_seed(70)
cfg = yaml.full_load(open("config/pretrain/vit-small-prefix-moe-v1-m6.yaml"))
m = cfg["backbone"].instantiate(device=torch.device("cuda"))
install(m, **cfg["prefix_moe"])
bank = m.get_block(3).mlp
with torch.autocast("cuda", torch.bfloat16):
    x = torch.randn(9, 40, 384, device="cuda", requires_grad=True)
    y = torch.compile(bank, fullgraph=True)(x)
    (y.float().square().mean() + 0.01 * bank.balance).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in bank.parameters())
    print("compiled M6 training dropout OK", flush=True)
m.eval().requires_grad_(False).bfloat16()


class Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m(x).visual_tokens


with torch.no_grad():
    x = torch.randn(2, 3, 32, 32, device="cuda", dtype=torch.bfloat16)
    encoder = Encoder()
    ep = torch.export.export(encoder, (x,), strict=True)
    print("encoder grouped projections", str(ep.graph).count("prefix_moe.project.default"), flush=True)
    torch.export.save(ep, sys.argv[1] + "/encoder-export.pt2")
    loaded = torch.export.load(sys.argv[1] + "/encoder-export.pt2").module()
    out = encoder(x)

    def check(y):
        rel = ((y - out).float().norm() / out.float().norm()).item()
        print("relative error", rel, flush=True)
        assert rel < 0.035

    check(loaded(x))
    path = torch._inductor.aoti_compile_and_package(ep, package_path=sys.argv[1] + "/encoder.pt2")
    pkg = torch._inductor.aoti_load_package(path)
    check(pkg(x))
