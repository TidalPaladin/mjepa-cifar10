"""Compare real inference time and exit allocations for frozen J."""

import ast
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


d = Path("/mnt/data/j-label-free-exits-v2")
rows = list(csv.DictReader((d / "comparison.csv").open()))
r = {s["key"]: s for s in rows}
fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 5.1), gridspec_kw={"width_ratios": [1.12, 1]})
fig.subplots_adjust(top=0.75, bottom=0.19, wspace=0.28, left=0.07, right=0.975)
fig.text(0.045, 0.918, "Frozen J   /   Which images get more computation?", fontsize=18, weight="bold", color="#112e46")
fig.text(
    0.045,
    0.85,
    "5,000 CIFAR-10 validation images   ·   Shared feature adapters and classifiers   ·   RTX 3090 at 250 W",
    fontsize=10.7,
    color="#526777",
)
colors = ["#606e82", "#057574", "#387cbd", "#a1549d", "#d06113", "#162338"]
for k, name, c in zip(
    "IJKLMS",
    [
        "I  Prototype entropy",
        "J  Marginal gain",
        "K  Neighbors",
        "L  Prototype stability",
        "M  Spatial safeguard",
        "Supervised",
    ],
    colors,
):
    pts = [(float(b["us"]), float(b["routed"])) for a, b in r.items() if a.startswith(k)]
    ax.plot(*zip(*pts), marker="o", ms=5, color=c, label=name, lw=1.8)
ax.scatter([float(r["A"]["us"])], [93.4], marker="*", s=100, color="#172f47")
ax.text(185.5, 93.14, "A", ha="center")
ax.set(xlabel="Median time per image (µs)", ylabel="Classification accuracy (%)", ylim=(90.9, 93.65), xlim=(137, 189))
ax.legend(frameon=False, fontsize=8.8, loc="lower right")
ks = ["S", "M", "L", "K", "J", "I"]
v = np.array([ast.literal_eval(r[k + "2.29"]["hist"]) for k in ks]) / 50
for i, c in enumerate(["#93cdf5", "#2776b2", "#214163", "#edb355"]):
    bx.barh(range(len(ks)), v[:, i], left=v[:, :i].sum(1), color=c, label=f"Exit {i + 1}", height=0.65)
    for j, w in enumerate(v[:, i]):
        if w > 7:
            bx.text(
                v[j, :i].sum() + w / 2,
                j,
                f"{w:.0f}%",
                ha="center",
                va="center",
                fontsize=9,
                color="#112e46" if i in [0, 3] else "white",
            )
bx.set(
    yticks=range(6),
    yticklabels=["Supervised", "M", "L", "K", "J", "I"],
    xlim=(0, 100),
    xlabel="Share of images at the fast budget (%)",
)
bx.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.98), fontsize=9, frameon=False, columnspacing=1.2)
for a in (ax, bx):
    a.spines[["top", "right", "left"]].set_visible(False)
    a.set_axisbelow(True)
ax.grid(axis="y", color="#d8e3ed")
fig.text(
    0.07,
    0.038,
    "Fast policies averaged 2.29–2.34 loops. A runs all four loops. Lines connect measured budgets.",
    fontsize=9,
    color="#526777",
)
fig.savefig(d / "exits.png", dpi=160)
