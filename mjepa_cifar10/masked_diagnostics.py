"""Diagnostics on the same first validation images and spatial masks each cycle."""

import torch
from mjepa.model import MJEPA, MJEPAPredictions
from torch import Tensor
from torch.nn import functional as F


def prediction_target(model: MJEPA, out: MJEPAPredictions) -> Tensor:
    if out.masked_target is not None:
        return out.masked_target
    return model._masked_target(out.target_mask, out.teacher_output.visual_tokens)


@torch.no_grad()
def target_metrics(model: MJEPA, out: MJEPAPredictions, previous: Tensor | None) -> tuple[dict[str, float], Tensor]:
    target = prediction_target(model, out).float()
    pred = out.pred.float()
    z = out.student_output.visual_tokens.float()
    cls = out.student_output.cls_tokens[:, 0].float()
    cov = torch.cov(cls.T)
    unit = F.normalize(z, dim=-1)
    n = z.size(1)
    values = {
        "target/variance": target.var(0).mean().item(),
        "target/zero_mse": target.square().mean().item(),
        "target/shuffled_mse": F.mse_loss(pred, target.roll(1, 0)).item(),
        "target/prediction_mse": F.mse_loss(pred, target).item(),
        "features/cls_variance": cov.diagonal().mean().item(),
        "features/cls_offdiag_rms": (cov - torch.diag(cov.diagonal())).square().mean().sqrt().item(),
        "features/patch_cosine": ((unit.sum(1).square().sum(-1).mean() - n) / (n * (n - 1))).item(),
        "features/centered_energy": z.var(1, correction=0).mean().item(),
    }
    if previous is not None:
        values["target/drift_mse"] = F.mse_loss(target, previous).item()
    return values, target.detach()
