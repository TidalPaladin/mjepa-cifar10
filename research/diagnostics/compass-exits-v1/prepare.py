"""Materialize isolated copies of the original J diagnostics for each checkpoint."""

import sys
from pathlib import Path


name = sys.argv[1]
if name not in {"reference", "cls", "dense"}:
    raise ValueError("Unknown checkpoint")
dest = Path(__file__).parent / name
dest.mkdir(exist_ok=True)
src = Path("research/diagnostics/j-label-free-exits-v1")
baseline = "logs/research/compass-loop-v3/runs/pretrain-j-norms-seed0"
run = baseline if name == "reference" else f"logs/research/compass-exits-v1/runs/pretrain-{name}-seed0"
for module in ("cache", "train", "policy", "evaluate", "bench"):
    code = (
        (src / f"{module}.py")
        .read_text()
        .replace("/mnt/data/j-label-free-exits-v1", str(dest))
        .replace("/mnt/data/j-exits/probes", str(dest))
        .replace(baseline, run)
    )
    if module == "train":
        code = code.replace('in "BCDEFGHI"', 'in "I"')
    (dest / f"{module}.py").write_text(code)
