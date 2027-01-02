from pathlib import Path

import torch
import yaml

import scripts.pretrain  # noqa: F401
from mjepa_cifar10.routing import install_choice


def location(arm):
    return Path("logs/research") / dict(
        j="compass-loop-v3/runs/pretrain-j-norms-seed0", choice="moe-routing-v2/runs/pretrain-choice-seed0"
    ).get(arm, f"moe-placement-v1/runs/pretrain-{arm}-seed0")


def build(arm, trained=False):
    p = location(arm)
    cfg = yaml.full_load(
        (p / "config.yaml" if trained else Path(f"config/pretrain/vit-small-moe-placement-v1-{arm}.yaml")).read_text()
    )["backbone"]
    m = cfg.instantiate()
    if arm != "j":
        install_choice(m, arm)
    if trained:
        m.load_state_dict(torch.load(p / "checkpoint.pt", mmap=True, map_location="cpu", weights_only=True)["teacher"])
    return m
