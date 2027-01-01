import io
import sys

import torch
import torch.nn.functional as F
from vit.fused import NormMLP

from mjepa_cifar10.prefix_kernels import project
from mjepa_cifar10.prefix_moe import PrefixExperts


torch.manual_seed(60)


def compare(xs, ys):
    vals = []
    for x, y in zip(xs, ys, strict=True):
        v = ((x.float() - y.float()).norm() / y.float().norm().clamp_min(1e-7)).item()
        assert v < 0.02, v
        vals.append(v)
    return max(vals)


for ns in [[0, 0, 277, 0], [128, 1, 69, 79], [1, 0, 0, 276]]:
    for k, n in [(384, 3072), (1536, 384), (3584, 384), (384, 7168)]:
        x, *w = [
            torch.randn(*s, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            for s in [(sum(ns), k)] + [(n, k)] * 4 + [(n,)] * 4
        ]
        e = torch.tensor(ns, device="cuda").cumsum(0, dtype=torch.int32)
        y = project(x, e, w[:4], w[4:])
        r = torch.cat([F.linear(t, a, b) for t, a, b in zip(x.split(ns), w[:4], w[4:])])
        g = torch.randn_like(y)
        print(
            ns,
            k,
            n,
            compare([y], [r]),
            compare(torch.autograd.grad(y, [x, *w], g), torch.autograd.grad(r, [x, *w], g)),
            flush=True,
        )
for shared in [False, True]:
    bank = PrefixExperts(
        NormMLP(384, 1536, activation="swiglu", dropout=0, num_global_tokens=8, device=torch.device("cuda")), 4, shared
    )
    x = torch.randn(7, 40, 384, device="cuda", requires_grad=True)

    def step(m):
        y = m(x)
        loss = y.float().square().mean() + 0.01 * bank.balance
        return [y, *torch.autograd.grad(loss, [x, *bank.parameters()])]

    with torch.autocast("cuda", torch.bfloat16):
        bank.fast = False
        ref = step(bank)
        bank.fast = True
        print("eager", shared, compare(step(bank), ref), flush=True)
        compiled = torch.compile(bank, fullgraph=True)
        print("compile", shared, compare(step(compiled), ref), flush=True)
    bank.eval().requires_grad_(False).bfloat16()
    x = x.detach().bfloat16()
    with torch.no_grad():
        ep = torch.export.export(bank, (x,), strict=True)
        stream = io.BytesIO()
        torch.export.save(ep, stream)
        stream.seek(0)
        loaded = torch.export.load(stream).module()
        print("export", shared, compare([loaded(x)], [bank(x)]), flush=True)
        if not shared:
            path = torch._inductor.aoti_compile_and_package(ep, package_path=sys.argv[1] + "/bank.pt2")
            pkg = torch._inductor.aoti_load_package(path)
            print("package", compare([pkg(x)], [bank(x)]), flush=True)
