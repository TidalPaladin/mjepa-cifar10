"""Matched initial gradient contributions on training images only."""

import json
import os
import sys
from pathlib import Path

import torch
import yaml


sys.path.insert(0, str(Path.cwd()))
from mjepa_cifar10.data import get_val_dataloader
from scripts.pretrain import instantiate_jepa


ds = get_val_dataloader([32, 32], 512, Path(os.environ["CIFAR10_DATA"]), 0).dataset
ids = json.loads(Path("/mnt/data/deploy-v1/J/indices.json").read_text())[:64]
assert not set(ids) & set(ds.indices)
x = torch.stack([ds.dataset[k][0] for k in ids]).cuda()


def run(p):
    torch.manual_seed(0)
    cfg = yaml.full_load(p.read_text())
    m = instantiate_jepa(cfg["backbone"], cfg["jepa"], torch.device("cuda"))
    ep = 0
    if m.gram_teacher is not None:
        m.update_gram_teacher(100)
        ep = 200
    torch.manual_seed(41)
    pred = m(x, 2, ep)
    t = pred.gram_teacher_output
    assert t is not None and t.shape == (64, 32, 384) and not t.requires_grad
    losses = m.compute_losses(pred, 0, ep)
    params = [p for p in m.student.parameters() if p.requires_grad]

    def grad(v):
        return torch.cat(
            [g.detach().flatten() for g in torch.autograd.grad(v, params, allow_unused=True) if g is not None]
        )

    g = grad(losses.gram_loss)
    torch.manual_seed(41)
    repeat = m(x, 2, ep)
    torch.testing.assert_close(repeat.student_output.visual_tokens, pred.student_output.visual_tokens)
    losses = m.compute_losses(repeat, 0, ep)
    base = losses.reduce() - losses.gram_loss
    other = grad(base)
    assert g.isfinite().all() and other.isfinite().all() and g.norm() > 0
    return dict(
        gram=losses.gram_loss.item(),
        base=base.item(),
        grad_ratio=(g.norm() / other.norm()).item(),
        alignment=torch.nn.functional.cosine_similarity(g, other, dim=0).item(),
        target_std=t.float().std().item(),
        extra_bytes=sum(p.nbytes for p in m.gram_teacher.parameters()) if m.gram_teacher else 0,
    )


stats = {}
for p in sorted(Path("config/pretrain").glob("vit-small-compass-gram-v1-*.yaml")):
    if "smoke" in p.name:
        continue
    stats[p.stem] = run(p)
    print(p.stem, stats[p.stem], flush=True)
Path(__file__).with_name("grad.json").write_text(json.dumps(stats, indent=2))
