"""Latency and probe tradeoff for the frozen routing screen."""

import csv

from schedule import dest


rows = list(csv.DictReader((dest / "latency.csv").open()))
parts = [
    '<svg xmlns="http://www.w3.org/2000/svg" width="1290" height="852" viewBox="0 0 1290 852">'
    '<rect width="100%" height="100%" fill="#fafbf9"/>'
]


def text(x, y, s, size=13, fill="#183141", anchor="start", weight=400):
    parts.append(
        f'<text x="{x}" y="{y}" font-family="sans-serif" font-size="{size}"'
        f' text-anchor="{anchor}" fill="{fill}" font-weight="{weight}">{s}</text>'
    )


def line(x, y, u, v, color="#dfe6e5", width=1):
    parts.append(f'<path d="M{x},{y} L{u},{v}" stroke="{color}" stroke-width="{width}" fill="none"/>')


text(36, 40, "Frozen J   /   How much latency does routing save?", 26, weight=650)
text(
    36,
    68,
    "Vertical axis shows the 8×8 CIFAR-10 combined probe (%)."
    " Horizontal axis shows measured GPU time per batch (ms) at the indicated grid.",
    15,
)
colors = ["#137e74", "#2c67b4", "#b05420", "#794693", "#1d2a33"]
for i, label in enumerate(["2 passes", "3 passes", "4 passes", "Equal-budget variants", "Uniform depth"]):
    x = 42 + i * 235
    line(x, 102, x + 24, 102, colors[i], 4)
    text(x + 32, 107, label, 14)
for i, grid in enumerate(["14", "16"]):
    for j, batch in enumerate(["1", "32", "512"]):
        left = 69 + 425 * j
        top = 169 + 320 * i
        data = {
            r["case"]: r
            for r in rows
            if r["batch"] == batch and r["grid"] == grid and not r["case"].startswith("R") and r["case"] != "uniform1"
        }
        ms = [float(r["median_ms"]) for r in data.values()]
        lo, hi = min(ms), max(ms)

        def pos(k):
            r = data[k]
            return left + 350 * (float(r["median_ms"]) - lo) / (hi - lo), top + (
                93.25 - float(r["cifar_combined"])
            ) * 70

        text(left, top - 17, f"{grid}×{grid} grid   ·   Batch {batch}", 17, weight=600)
        for acc in range(90, 94):
            y = top + (93.25 - acc) * 70
            line(left, y, left + 350, y)
            text(left - 9, y + 5, acc, anchor="end")
        for tick in range(5):
            x = left + 350 * tick / 4
            text(x, top + 255, f"{lo + (hi - lo) * tick / 4:.2f}", 12, anchor="middle")
        for idx, keys in enumerate(
            [[k for k in data if k.startswith(f"Ld{depth}")] for depth in (2, 3, 4)]
            + [["Lfront", "Llinear", "Lpersistent"], ["uniform2", "uniform3", "uniform4"]]
        ):
            keys = sorted(keys)
            for u, v in zip(keys, keys[1:]):
                if idx < 3:
                    line(*pos(u), *pos(v), colors[idx], 1.5)
            for k in keys:
                x, y = pos(k)
                if idx == 4:
                    parts.append(f'<rect x="{x - 5}" y="{y - 5}" width="10" height="10" fill="{colors[idx]}"/>')
                    text(x, y - 10, "U" + k[-1], 12, anchor="middle", weight=650)
                else:
                    parts.append(f'<circle cx="{x}" cy="{y}" r="4" fill="{colors[idx]}" stroke="white"/>')
text(
    36,
    812,
    "Lines connect increasing retention from 25% to 87.5%."
    " Squares show uniform depth. The one-pass control and random controls are in the tables.",
    14,
)
text(
    36,
    836,
    "RTX 3090 at 250 W   ·   BF16 CUDA graph replay   ·  "
    " Median of three trial medians   ·   Larger-grid accuracy remains untested.",
    14,
)
(dest / "tradeoffs.svg").write_text("".join(parts) + "</svg>")
