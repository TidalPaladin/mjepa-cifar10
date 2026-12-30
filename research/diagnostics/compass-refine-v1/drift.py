"""Check weight motion versus the original online and EMA encoders."""

import csv
import json
from pathlib import Path

import torch

from mjepa_cifar10.refinement import SOURCE


ROOT = Path(__file__).resolve().parent


def read(p):
    return torch.load(p, weights_only=True, mmap=True, map_location="cpu")


def distance(x, y, keys):
    num = sum((x[k].double() - y[k].double()).square().sum() for k in keys)
    den = sum(y[k].double().square().sum() for k in keys)
    return (num / den).sqrt().item()


src = read(SOURCE)
rows = []
for path in sorted(ROOT.glob("??/done.json")):
    info = json.loads(path.read_text())
    ck = read(Path(info["run"]) / "checkpoint.pt")
    k = info["case"]
    enc = [
        name for name in src["backbone"] if not name.startswith("heads.") and src["backbone"][name].is_floating_point()
    ]
    matrix = [n for n in enc if n.startswith("blocks.") and src["backbone"][n].ndim == 2 and n.endswith("weight")]
    assert len(matrix) >= 48
    row = dict(
        case=k,
        original_student_change=distance(ck["backbone"], src["backbone"], enc),
        projection_change=distance(ck["backbone"], src["backbone"], matrix),
        teacher_change=distance(ck["teacher"], src["teacher"], enc),
        teacher_to_original_student=distance(ck["teacher"], src["backbone"], enc),
    )
    if k.startswith("p"):
        assert row["projection_change"] == 0
    if k.startswith("p") and k != "p0":
        assert row["original_student_change"] == 0
    row["extra_parameters"] = sum(p.numel() for n, p in ck["teacher"].items() if n.startswith("extra."))
    if k == "p5":
        gates = {
            n: dict(mean_abs=t.abs().mean().item(), max_abs=t.abs().max().item())
            for n, t in ck["teacher"].items()
            if n.endswith("_gate")
        }
        (ROOT / "gates.json").write_text(json.dumps(gates, indent=2))
    rows.append(row)
with (ROOT / "drift.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
