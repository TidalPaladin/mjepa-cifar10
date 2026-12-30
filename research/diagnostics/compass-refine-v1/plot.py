"""Online validation accuracy at each local epoch, plotted against elapsed training time."""

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parent
rows = list(csv.DictReader((ROOT / "curves.csv").open()))
svg = [
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 460" '
    'font-family="sans-serif" fill="#18354a"><rect width="100%" height="100%" fill="white"/>'
]


def text(x, y, v, size=15, align="start", bold=400):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{align}" font-weight="{bold}">{v}</text>')


text(40, 43, "Pretrained A  /  50-epoch continuation", 25, bold=700)
text(40, 72, "CIFAR-10 validation accuracy (%)   ·   Seed 0   ·   One point per epoch", 16)


def y(v):
    return 377 - (v - 91.8) * 215


def x(v):
    return 90 + v * 29


for v in (91.8, 92, 92.2, 92.4, 92.6, 92.8, 93):
    svg.append(f'<path d="M90 {y(v)}H914" stroke="#dce4ea"/>')
    text(78, y(v) + 5, f"{v:.1f}", 14, "end")
for i in range(0, 28, 5):
    text(x(i), 403, i, 14, "middle")
text(500, 438, "Active training time (minutes)", 16, "middle")
svg.append(f'<path d="M90 {y(92.56)}H914" stroke="#687983" stroke-dasharray="5 4"/>')
text(924, y(92.56) + 5, "A", 14)
for k, c, label, offset in [("r0", "#007b73", "R0 · 12 blocks", 105), ("r3", "#ba5422", "R3 · 16 blocks", 335)]:
    pts = [(x(float(r["active_seconds"]) / 60), y(float(r["accuracy"]))) for r in rows if r["case"] == k]
    assert len(pts) == 50
    svg.append(
        f'<path d="M{offset} 98h30" stroke="{c}" stroke-width="4"/>'
        f'<polyline fill="none" stroke="{c}" stroke-width="2.7" points="'
        + " ".join(f"{a:.2f},{b:.2f}" for a, b in pts)
        + '"/>'
    )
    text(offset + 40, 103, label, 15, bold=600)
    for a, b in pts:
        svg.append(f'<circle cx="{a}" cy="{b}" r="2.5" fill="{c}"/>')
svg.append("</svg>")
(ROOT / "continuation.svg").write_text("\n".join(svg))
