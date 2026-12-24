"""Step-zero diagnostics only. Run with the ViT checkout first on PYTHONPATH."""

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torchvision.datasets import CIFAR10
from vit.explain.trace import trace_vit
from vit.explain.types import ForwardArgs, TraceConfig
from vit.initialization import init_linear
from vit.layer_scale import LayerScale

from mjepa_cifar10.data import MEAN, STD, build_stratified_split_indices
from scripts.pretrain import instantiate_jepa


CASES = {
    "baseline": {},
    "scale": {"layer_scale": 0.1},
    "depth": {"residual_init": "depth_scaled"},
    "both": {"residual_init": "depth_scaled", "layer_scale": 0.1},
}
for name, patch, qk in (("orthogonal", True, False), ("correlated", False, True), ("combined", True, True)):
    CASES[name] = dict(
        CASES["both"],
        patch_init="orthogonal" if patch else "standard",
        attention_init="correlated_qk" if qk else "standard",
        qk_init_correlation=0.5,
    )


def batch(root):
    data = CIFAR10(root, train=True, download=False)
    train = build_stratified_split_indices(data.targets).train_indices
    ids = torch.randperm(len(train), generator=torch.Generator().manual_seed(42))[:16]
    x = torch.tensor(data.data[[train[i] for i in ids]]).permute(0, 3, 1, 2).float() / 255
    return ((x - torch.tensor(MEAN)[None, :, None, None]) / torch.tensor(STD)[None, :, None, None]).cuda()


def rank(x):
    x = x.float().flatten(0, -2)
    x = x - x.mean(0)
    p = torch.linalg.eigvalsh(x.T @ x).clamp_min(0)
    if p.sum() == 0:
        return 0.0
    p = p / p.sum()
    return float((-torch.special.xlogy(p, p).sum()).exp())


def fraction(x):
    x = x.float()
    return float((x - x.mean(0)).norm() / x.norm().clamp_min(1e-20))


@torch.no_grad()
def inspect_encoder(model, x, grid):
    model.eval()
    trace = trace_vit(model, x, TraceConfig(), ForwardArgs(rope_seed=0))
    prefix = model.prefix_length
    coords = torch.cartesian_prod(*[torch.linspace(0, 1, grid, device=x.device)] * 2)
    distance = torch.cdist(coords, coords) / math.sqrt(2)
    distance.fill_diagonal_(0)
    layers = []
    for layer in trace.layers:
        a = layer.attention_probabilities[:, :, prefix:, prefix:].float()
        a = a / a.sum(-1, keepdim=True)
        before = layer.residual_pre
        mid = layer.residual_post_attention
        after = layer.residual_post
        layers.append(
            dict(
                entropy=float(-torch.special.xlogy(a, a).sum(-1).mean() / math.log(grid**2)),
                distance=float((a * distance).sum(-1).mean()),
                off_diagonal_distance=float(
                    ((a * distance).sum(-1) / (1 - a.diagonal(dim1=-2, dim2=-1)).clamp_min(1e-7)).mean()
                ),
                self_mass=float(a.diagonal(dim1=-2, dim2=-1).mean()),
                attention_ratio=float((mid - before).norm() / before.norm()),
                mlp_ratio=float((after - mid).norm() / mid.norm()),
            )
        )
    stem = trace.layers[0].residual_pre[:, prefix:]
    out = trace.layers[-1].residual_post[:, prefix:]
    return dict(
        cls_fraction=fraction(trace.features.cls_tokens),
        visual_rank=rank(trace.features.visual_tokens),
        visual_change=float((out - stem).norm() / stem.norm()),
        layers=layers,
    )


def grad_norm(module):
    values = [p.grad.float().square().sum() for p in module.parameters() if p.grad is not None]
    return float(torch.stack(values).sum().sqrt()) if values else 0.0


def backward(model, x):
    model.train()
    model.zero_grad(set_to_none=True)
    torch.manual_seed(314)
    y = model(x, 2, 0)
    losses = model.compute_losses(y, 0, 0)
    target = model._masked_target(y.target_mask, y.teacher_output.visual_tokens).float()
    # Isolate the masked prediction signal from SIGReg and the detached probe.
    prediction = losses.jepa_loss + losses.jepa_loss_cls
    prediction.backward()
    result = dict(
        loss=float(losses.jepa_loss.detach()),
        cls_loss=float(torch.as_tensor(losses.jepa_loss_cls).detach()),
        target_rank=rank(target),
        target_std=float(target.flatten(0, 1).std(0).mean()),
        encoder_grads=[grad_norm(b) for b in model.student.blocks],
        predictor_grads=[grad_norm(b) for b in model.predictor.blocks],
    )
    assert not any(p.grad is not None for p in model.teacher.parameters())
    return result


@torch.no_grad()
def open_predictor(predictor):
    # Separate diagnostic control. Never modify the teacher or student.
    torch.manual_seed(999)
    for i, b in enumerate(predictor.blocks, 1):
        for projection in (b.cross_attention.out_proj, b.mlp.fc2):
            init_linear(projection)
            projection.weight.div_(math.sqrt(2 * i))
        for module in b.modules():
            if isinstance(module, LayerScale):
                module.reset_parameters(0.1)


def textures(size):
    """Random fields with power at native resolution and across spatial scales."""
    g = torch.Generator().manual_seed(42)
    x = torch.zeros(16, 3, size, size)
    for side in (4, 8, 16, 32, 64, 128, size):
        if side <= size:
            x += F.interpolate(
                torch.randn(16, 3, side, side, generator=g), size=(size, size), mode="bilinear", align_corners=False
            )
        if side == size:
            break
    return (x / x.std()).cuda()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cifar-root", type=Path, help="Use training images instead of synthetic textures")
    args = parser.parse_args()
    cfg = yaml.full_load(Path("config/pretrain/vit-small-compass-replay-v1-normuon.yaml").read_text())
    images = batch(args.cifar_root) if args.cifar_root else None
    for grid, patch in [(8, 4), (14, 16), (16, 14)]:
        size = grid * patch
        x = (
            textures(size)
            if images is None
            else F.interpolate(images, size=(size, size), mode="bilinear", align_corners=False)
        )
        for seed in range(3):
            for name, options in CASES.items():
                torch.manual_seed(seed)
                config = replace(cfg["backbone"], img_size=(size, size), patch_size=(patch, patch), **options)
                model = instantiate_jepa(config, cfg["jepa"], torch.device("cuda"))
                record: dict[str, object] = dict(
                    source="textures" if images is None else "cifar10-train",
                    grid=grid,
                    case=name,
                    seed=seed,
                    **inspect_encoder(model.student, x, grid),
                )
                record["original_predictor"] = backward(model, x)
                open_predictor(model.predictor)
                record["scaled_predictor"] = backward(model, x)
                print(json.dumps(record, allow_nan=False), flush=True)
                del model


if __name__ == "__main__":
    main()
