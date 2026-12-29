import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


p = Path(__file__).parent
fig, axes = plt.subplots(1, 3, figsize=(12, 4.25))
for n, title, color, marker in [
    ("reference", "J baseline", "#244e79", "o"),
    ("cls", "CLS alignment", "#bb4b16", "s"),
    ("dense", "CLS + patch alignment", "#008274", "^"),
]:
    d = json.loads((p / n / "results.json").read_text())
    for ax, key, heading in zip(
        axes,
        ["cls", "visual", "flip"],
        ["Frozen CLS accuracy", "Mean patch accuracy", "Mirrored patch retrieval"],
        strict=True,
    ):
        vals = [d[f"fixed{i}"][key] * 100 for i in range(1, 5)]
        ax.plot(range(1, 5), vals, marker=marker, label=title, lw=2.25, color=color, ms=6)
        ax.set(title=heading, xticks=[1, 2, 3, 4], xlabel="Exit")
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.grid(axis="y", alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(x=0.08, y=0.12)
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.92))
fig.suptitle("CIFAR-10   /   Frozen EMA encoder at 400 epochs   /   Seed 0", fontsize=14, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.82))
fig.savefig(p / "exits.png", dpi=180, bbox_inches="tight")
