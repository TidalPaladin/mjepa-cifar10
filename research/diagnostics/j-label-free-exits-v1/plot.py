"""Render paired diagnostic figures from the completed CSV."""

import ast
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


d = Path("/mnt/data/j-label-free-exits-v1")
r = {x["key"]: x for x in csv.DictReader(open(d / "comparison.csv"))}
fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1.12, 1]})
fig.subplots_adjust(top=0.76, bottom=0.19, wspace=0.26, left=0.07, right=0.975)
fig.text(0.045, 0.918, "J  /  Which images get another loop?", fontsize=19, weight="bold", color="#112e46")
fig.text(
    0.045,
    0.853,
    "CIFAR-10 validation   ·   5,000 images   ·   Same exit classifiers for every policy   ·   RTX 3090, 250 W",
    fontsize=11,
    color="#526777",
)
colors = ["#1661a8", "#9b5ea6", "#c36125", "#058274", "#172f47"]
for k, label, c in zip(
    "BEGIS", ["B  CLS change", "E  CLS error", "G  Combined error", "I  Prototypes", "Supervised confidence"], colors
):
    pts = [(float(b["us"]), float(b["routed"])) for a, b in r.items() if a.startswith(k)]
    ax.plot(*zip(*pts), marker="o", ms=5, color=c, label=label, lw=1.8)
ax.scatter([float(r["A"]["us"])], [93.4], marker="*", s=110, color="#172f47")
ax.text(185.5, 93.1, "A", ha="center")
ax.set(xlabel="Median time per image (µs)", ylabel="Classification accuracy (%)", ylim=(89.95, 93.72), xlim=(130, 190))
ax.legend(frameon=False, fontsize=9, loc="lower right")
ks = ["S", "I", "G", "E", "B"]
v = np.array([ast.literal_eval(r[k + "2.29"]["hist"]) for k in ks]) / 50
for i, c in enumerate(["#8fc8f1", "#2676b2", "#214163", "#ecab51"]):
    bx.barh(range(len(ks)), v[:, i], left=v[:, :i].sum(1), color=c, label=str(i + 1), height=0.63)
    for j, w in enumerate(v[:, i]):
        if w > 9:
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
    yticks=range(5),
    yticklabels=["Supervised", "I", "G", "E", "B"],
    xlim=(0, 100),
    xlabel="Images exiting at each loop (%)",
)
bx.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.98), fontsize=9, frameon=False)
for a in (ax, bx):
    a.spines[["top", "right", "left"]].set_visible(False)
    a.set_axisbelow(True)
ax.grid(axis="y", color="#d8e3ed")
fig.text(
    0.07,
    0.038,
    "Right panel uses the 2.29-loop target. Actual averages range from 2.23 to 2.34. A runs all four loops.",
    fontsize=9,
    color="#526777",
)
fig.savefig(d / "exits.png", dpi=160)
