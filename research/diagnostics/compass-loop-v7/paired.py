"""Paired image sampling uncertainty conditional on trained models and fitted probes."""

import json
from pathlib import Path

import torch


root = Path(__file__).parent


def load(name):
    return torch.load(root / name / "per-image.pt", map_location="cpu", weights_only=True)


ref = load("reference")
out = {}
for name in list(json.loads((root / "training.json").read_text()))[1:]:
    data = load(name)
    row = {}
    for key, metric in [
        ("I2.29", "average"),
        ("S2.29", "average"),
        ("fixed4", "average"),
        ("fixed2", "visual"),
        ("fixed2", "flip"),
        ("I2.29", "flip"),
    ]:
        delta = (data[key][metric].double() - ref[key][metric].double()) * 100
        assert delta.shape == (5000,)
        mean = delta.mean().item()
        radius = 1.96 * delta.std().item() / len(delta) ** 0.5
        row[key + "_" + metric] = dict(delta_pp=mean, lower=mean - radius, upper=mean + radius)
    out[name] = row
(root / "paired.json").write_text(json.dumps(out, indent=2))
