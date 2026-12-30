"""Paired source-image resampling, conditional on the fitted weights and calibration."""

import json
from pathlib import Path

import torch


base = Path("/mnt/data/deploy-v1")


def get(k, f):
    return torch.load(base / k / f, weights_only=True, map_location="cpu")


def hits(k, h):
    y = get(k, "labels.pt")[-5000:]
    return get(k, f"global{h}.pt")[1].argmax(-1) == y


ev = {k: get(k, "evidence.pt") for k in "AJT"}


def hit(k, r):
    return ev[k][r][1][2]


def compute():
    rows = {}
    for k in ["A", "T"]:
        for r in ["F1", "F2", "F3", "F4", "I2.29", "S2.29"]:
            rows[f"J-{k}/{r}"] = hit("J", r).float() - hit(k, r).float()
    rows["J3-A4"] = hit("J", "F3").float() - hit("A", "F4").float()
    for h in range(1, 6):
        for i, x in enumerate(hits("J", h).float() - hits("J", 0).float()):
            rows[f"J-H{h}-H0/F{i + 1}"] = x
    effects = {k: get(k, "effects.pt") for k in "AJ"}
    for a, b in [("I", "F4"), ("F1", "F1"), ("F2", "F2"), ("F4", "F4"), ("I", "I"), ("F1", "F4")]:
        for m, tag in [(0, "sens"), (1, "loc")]:
            rows[f"J{a}-A{b}/{tag}"] = effects["J"]["H0", a][m].float() - effects["A"]["H0", b][m].float()
            if a != b:
                rows[f"J{a}-J{b}/{tag}"] = effects["J"]["H0", a][m].float() - effects["J"]["H0", b][m].float()
    info = get("", "val.pt")[1]
    masks = {"all": torch.ones(5000, dtype=torch.bool), "weak": (info["width"] <= 2) & (info["band"] == 0)}
    out = {}
    torch.manual_seed(17)
    for group, sel in masks.items():
        take = {k: v for k, v in rows.items() if group == "all" or k.endswith(("sens", "loc"))}
        v = torch.stack(list(take.values()))[:, sel].T * 100
        chunks = []
        for _ in range(40):
            counts = torch.zeros((250, len(v))).scatter_add_(
                1, torch.randint(len(v), (250, len(v))), torch.ones((250, len(v)))
            )
            chunks.append(counts @ v / len(v))
        lo, hi = torch.cat(chunks).quantile(torch.tensor([0.025, 0.975]), dim=0)
        out[group] = {k: [float(a), float(b), float(c)] for k, a, b, c in zip(take, v.mean(0), lo, hi)}
    (base / "intervals.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    compute()
