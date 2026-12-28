import json
import sys
from pathlib import Path

import torch
import yaml


sys.path.insert(0, str(Path.cwd()))
from mjepa_cifar10.context_counts import ContextCounts
from scripts.pretrain import instantiate_jepa


def check(k):
    torch.manual_seed(0)
    cfg = yaml.full_load(Path(f"config/pretrain/vit-small-compass-loop-v6-{k}.yaml").read_text())
    m = instantiate_jepa(cfg["backbone"], cfg["jepa"], torch.device("cuda"))
    opt, _ = cfg["optimizer"].instantiate(m, 17400)
    params = [id(p) for g in opt.param_groups for p in g["params"]]
    assert len(params) == len(set(params)) == sum(p.requires_grad for p in m.parameters())
    calls = []
    for i, block in enumerate(m.student.blocks):
        block.register_forward_hook(lambda module, args, result, i=i: calls.append(i))
    counts = ContextCounts()
    with counts.observe(m.student):
        o = m(torch.randn(32, 3, 32, 32, device="cuda"), 2, 0)
    counts.record(o.student_output.visual_tokens)
    assert len(calls) == 12 and (k == "t" or counts.metrics()["context/mean_iterations"] == 3)
    loss = m.compute_losses(o, 0, 0).reduce() + o.probes["cls"].float().square().mean()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters() if p.requires_grad)
    assert all(p.grad is None for p in m.teacher.parameters())
    v = {n: float(p.grad.float().norm()) for n, p in m.student.named_parameters() if "norm" in n or "layer_scale" in n}
    assert min(v.values()) > 0
    print(
        json.dumps(
            dict(
                case=k,
                encoder=sum(p.numel() for n, p in m.student.named_parameters() if not n.startswith("heads.")),
                predictor=sum(p.numel() for p in m.predictor.parameters()),
                order=calls,
                norms=len(v),
                minimum=min(v.values()),
                loss=loss.item(),
            )
        ),
        flush=True,
    )


for k in "uvt":
    check(k)
