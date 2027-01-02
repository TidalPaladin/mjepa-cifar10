from pathlib import Path

import torch
import yaml

import scripts.pretrain  # noqa: F401
from mjepa_cifar10.prefix_moe import install
from mjepa_cifar10.routing import ReuseViT, install_choice


def build(arm, trained=False):
    key = "choice" if arm in ["m3", "choice", "batch"] else "reuse"
    cfg = yaml.full_load(Path(f"config/pretrain/vit-small-moe-routing-v2-{key}.yaml").read_text())["backbone"]
    if key == "choice":
        m = cfg.instantiate()
        if arm == "m3":
            install(m, 4)
        else:
            install_choice(m)
            m.get_block(3).mlp.batch_choice = arm == "batch"
    else:
        m = ReuseViT(cfg)
        m.reuse = arm != "r"
    if trained:
        d = Path(
            dict(
                r="../../cifar-moe-study/mjepa-cifar10/logs/research/compass-moe-v1/runs/pretrain-r-learned-seed0",
                m3="logs/research/prefix-moe-v1/runs/pretrain-m3-seed0",
            ).get(arm, f"logs/research/moe-routing-v2/runs/pretrain-{key}-seed0")
        )
        state = torch.load(d / "checkpoint.pt", map_location="cpu", mmap=True, weights_only=True)["teacher"]
        if arm == "r":

            def convert(k):
                if k.startswith(("blocks.4.", "blocks.5.")):
                    return (
                        k.replace(".mlp.", ".mlp.base.")
                        .replace(".experts.up.", ".mlp.extra_up.")
                        .replace(".experts.down.", ".mlp.extra_down.")
                        .replace(".experts.router.", ".mlp.router.")
                    )
                return k

            state = {convert(k): v for k, v in state.items()}
        m.load_state_dict(state)
    return m
