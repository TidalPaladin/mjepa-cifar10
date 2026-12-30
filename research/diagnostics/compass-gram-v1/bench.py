"""Resident FP32 Gram objectives on half-visible 384-dimensional tokens."""

import csv
from pathlib import Path

import torch
from mjepa.gram import compiled_geometry as geometry
from mjepa.gram import dual
from mjepa.jepa import compute_gram_loss
from torch.nn import functional as F


torch._dynamo.config.recompile_limit = 64
torch.manual_seed(0)
torch.set_float32_matmul_precision("highest")
rows = []
print(torch.cuda.get_device_name(), torch.__version__, flush=True)
for g in (8, 14, 16, 32, 64):
    n = g * g // 2
    b = min(512, 16384 // n)
    mask = torch.rand(b, g * g, device="cuda").argsort(1) < n
    x = torch.randn(b, n, 384, device="cuda", requires_grad=True)
    y = torch.randn_like(x)

    def loss(k):
        if k == "reference":
            return compute_gram_loss(x, y, remove_neg=False)
        if k == "dual":
            return dual(F.normalize(x, dim=-1), F.normalize(y, dim=-1))
        return geometry(x, y, k, mask, (g, g))

    ref = loss("reference")
    grad = torch.autograd.grad(ref, x)[0]
    for mode in ("reference", "dual", "ema_first", "centered", "local", "cka"):
        a = loss(mode)
        dx = torch.autograd.grad(a, x)[0]
        assert a.isfinite() and dx.isfinite().all()
        if mode in {"ema_first", "dual"}:
            torch.testing.assert_close(a, ref, atol=1e-7, rtol=1e-4)
            assert (dx - grad).norm() / grad.norm() < 0.001
        for backward in (False, True):

            def step():
                if backward:
                    torch.autograd.grad(loss(mode), x)
                else:
                    with torch.no_grad():
                        loss(mode)

            for _ in range(8):
                step()
            torch.cuda.synchronize()
            start = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            stamps = [torch.cuda.Event(enable_timing=True) for _ in range(41)]
            stamps[0].record()
            for e in stamps[1:]:
                step()
                e.record()
            torch.cuda.synchronize()
            us = torch.tensor([i.elapsed_time(j) * 1000 for i, j in zip(stamps, stamps[1:])])
            rows.append(
                dict(
                    grid=g,
                    n=n,
                    batch=b,
                    mode=mode,
                    backward=backward,
                    p50_us=us.median().item(),
                    p90_us=us.quantile(0.9).item(),
                    peak_MiB=(torch.cuda.max_memory_allocated() - start) / 2**20,
                )
            )
    print(g, rows[-1], flush=True)
with Path(__file__).with_name("bench.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
