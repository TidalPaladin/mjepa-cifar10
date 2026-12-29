"""Materialize isolated copies of the original J diagnostics for each checkpoint."""

import sys
from pathlib import Path


name = sys.argv[1]
if name not in {"reference", "w-moderate", "x-strong", "y-anchor", "z-rank", "aa-staged"}:
    raise ValueError("Unknown checkpoint")
dest = Path(__file__).parent / name
dest.mkdir(exist_ok=True)
src = Path("research/diagnostics/j-label-free-exits-v1")
baseline = "logs/research/compass-loop-v3/runs/pretrain-j-norms-seed0"
suffix = "" if name[0] in "wx" else "-core"
run = baseline if name == "reference" else f"logs/research/compass-loop-v7{suffix}/runs/pretrain-{name}-seed0"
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
    if module == "bench":
        code = (
            code.replace(
                "h = m._run_blocks(h, rot, 0, 4, 0)",
                "h = m._run_blocks(h, rot, 0, 4, 0)\n        anchor = m.visual_anchor(h)",
            )
            .replace("h, rot, 4, 6, i)", "h, rot, 4, 6, i, anchor=anchor)")
            .replace(
                "        active = active.index_select",
                "        if anchor is not None:\n            anchor = anchor.index_select(0, keep)\n        "
                "active = active.index_select",
            )
            .replace(
                "out.index_copy_(0, active, y)",
                "out.index_copy_(0, active, torch.cat(((z[:, :1]+z[:, 1:].mean(1,keepdim=True))*0.5, y[:, 1:]),1))",
            )
            .replace(
                "torch.cat([f.cls_tokens, f.visual_tokens], 1).float()",
                "torch.cat([(f.cls_tokens.float()+f.visual_tokens.float().mean(1,keepdim=True))*0.5, "
                "f.visual_tokens.float()], 1)",
            )
        )
    (dest / f"{module}.py").write_text(code)
