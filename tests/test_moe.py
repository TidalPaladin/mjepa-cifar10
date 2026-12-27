from dataclasses import replace
from pathlib import Path

import pytest
import torch
import yaml
from vit import ViTConfig

from mjepa_cifar10.pretrain import observe_routers


@pytest.mark.parametrize("case,policy", [("q", "fixed"), ("r", "learned")])
def test_expert_config(case, policy):
    root = Path("config/pretrain")
    cfg = yaml.full_load((root / f"vit-small-compass-moe-v1-{case}.yaml").read_text())
    control = yaml.full_load((root / "vit-small-compass-loop-v1-d.yaml").read_text())
    assert cfg.pop("backbone") == replace(control.pop("backbone"), recurrent_routing=policy)
    assert cfg == control


def test_router_balance():
    model = ViTConfig(
        3,
        (4, 4),
        (32, 32),
        2,
        64,
        128,
        4,
        dtype=torch.float32,
        recurrent_blocks=1,
        recurrent_iterations=2,
        recurrent_routing="learned",
        residual_init="depth_scaled",
        activation="swiglu",
    ).instantiate()
    with observe_routers(model) as stats:
        model(torch.randn(2, 3, 32, 32))
    assert len(stats) == 2
    loss, loads = stats[0]
    torch.testing.assert_close(loads.sum(), torch.tensor(1.0))
    loss.backward()
    bank = model.get_block(-1).experts
    assert bank is not None and bank.router is not None
    assert bank.router.weight.grad is not None
    assert not bank.router._forward_hooks
