"""Draw the dense-depth sweep with separate scales for each metric."""

import csv

from schedule import dest


with (dest / "stress.csv").open() as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 58
s = [
    '<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="660">',
    '<rect width="100%" height="100%" fill="#fafbf9"/>',
]


def label(x, y, value, size=14, anchor="start"):
    s.append(
        f'<text x="{x}" y="{y}" fill="#1b3441" font-family="sans-serif" font-size="{size}"'
        f' text-anchor="{anchor}">{value}</text>'
    )


def line(points, c, w=1):
    s.append(f'<polyline points="{points}" fill="none" stroke="{c}" stroke-width="{w}"/>')


label(45, 40, "How far can frozen J go past four trained visits?", 26)
colors = {"keep_ending": "#00766d", "repeat_final": "#b65326"}
for i, (method, name) in enumerate(zip(colors, ["Repeat slot 3, finish with slot 4", "Repeat slot 4"], strict=True)):
    x = 50 + i * 420
    line(f"{x},76 {x + 30},76", colors[method], 4)
    label(x + 40, 81, name, 16)
for i, (key, name, low, high) in enumerate(
    [
        ("accuracy", "Combined probe accuracy (%)", 90, 94),
        ("mirror", "Mirror retrieval (%)", 45, 85),
        ("localization", "Signal localization (%)", 15, 43),
    ]
):
    top = 125 + 164 * i
    label(48, top, name, 16)

    def y(v):
        return top + 130 - 110 * (v - low) / (high - low)

    def x(n):
        return 90 + 33 * (n - 4)

    for a in [low, (low + high) / 2, high]:
        label(77, y(a) + 4, f"{a:g}", 14, "end")
        line(f"90,{y(a)} 1014,{y(a)}", "#d6ddde")
    for method, color in colors.items():
        p = " ".join(f"{x(int(r['visits']))},{y(float(r[key]))}" for r in rows if r["path"] == method)
        line(p, color, 3)
for n in range(4, 33, 4):
    label(x(n), 610, n, 15, "middle")
label(540, 641, "Total recurrent visits on the CIFAR-10 validation set", 16, "middle")
(dest / "depth.svg").write_text("".join(s) + "</svg>")
