from pathlib import Path

import torch
import yaml

import scripts.pretrain  # noqa: F401
from mjepa_cifar10.streams import install_streams


def location(arm):
    return Path("logs/research") / dict(j="compass-loop-v3/runs/pretrain-j-norms-seed0").get(
        arm, f"compass-stream-v1/runs/pretrain-{arm}-seed0"
    )


def build(arm, trained=False):
    p = location(arm)
    cfg = yaml.full_load(
        (p / "config.yaml" if trained else Path(f"config/pretrain/vit-small-compass-stream-v1-{arm}.yaml")).read_text()
    )["backbone"]
    m = cfg.instantiate()
    if arm != "j":
        install_streams(m, arm)
    if trained:
        m.load_state_dict(torch.load(p / "checkpoint.pt", mmap=True, map_location="cpu", weights_only=True)["teacher"])
    return m
