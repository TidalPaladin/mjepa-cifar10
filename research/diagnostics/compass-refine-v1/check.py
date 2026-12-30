"""Verify one accumulated update and EMA, using the source checkpoint and synthetic images."""

import sys
from dataclasses import replace
from pathlib import Path

import torch
import yaml

from mjepa_cifar10.pretrain import run_optimizer_step
from mjepa_cifar10.refinement import SOURCE, prepare, set_gain
from scripts.pretrain import instantiate_jepa


def check(k):
    torch.manual_seed(0)
    cfg = yaml.full_load(Path("config/pretrain/vit-small-compass-init-v1-d-orthogonal.yaml").read_text())
    cfg["jepa"].use_gram_anchoring = False
    cfg["jepa"].gram_start_epoch = None
    m = instantiate_jepa(cfg["backbone"], cfg["jepa"], torch.device("cuda"), refinement=True)
    cfg["optimizer"] = replace(cfg["optimizer"], lr=0.0004, adamw_lr=0.0002)
    o, s = prepare(m, cfg["optimizer"], 870, k)
    ck = torch.load(SOURCE, map_location="cpu", weights_only=True, mmap=True)
    for key, net in [("backbone", m.student), ("teacher", m.teacher), ("predictor", m.predictor)]:
        assert all(torch.equal(p.cpu(), net.state_dict()[n].cpu()) for n, p in ck[key].items())
    for name, op in o.optimizers.items():
        for p, v in op.state.items():
            assert p.requires_grad
            for slot, a in v.items():
                if slot in ("exp_avg", "exp_avg_sq", "momentum_buffer"):
                    assert a.shape == p.shape
    set_gain(m, 0)
    x = torch.randn(16, 3, 32, 32, device="cuda")
    m.train()
    for update in range(2):
        prev = [p.clone() for p in m.teacher.parameters()]
        for _ in range(2):
            out = m(x, 2, 0)
            loss = m.compute_losses(out, update, 0).reduce() + torch.nn.functional.cross_entropy(
                out.probes["cls"], torch.arange(16, device="cuda") % 10
            )
            loss.backward()
            m.assert_student_params_have_grad(0)
            m.assert_predictor_params_have_grad(0)
        dead = [n for n, p in m.student.extra.named_parameters() if p.grad.abs().sum() == 0]
        if k != "p5" or update:
            assert not dead, dead
        run_optimizer_step(o, s, update, 870, update_teacher=lambda: m.update_teacher(update, 870))
        for a, b, c in zip(prev, m.student.parameters(), m.teacher.parameters(), strict=True):
            torch.testing.assert_close(a.lerp(b.detach(), 0.02), c, rtol=1e-5, atol=1e-6)
        assert loss.isfinite()
    print(k, len(dead), sum(p.numel() for p in m.student.extra.parameters()), loss.item(), flush=True)


for k in sys.argv[1:]:
    check(k)
