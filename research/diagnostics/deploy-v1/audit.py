"""Paired AUROC contrasts, source counts, head sizes and observed operating points."""

import csv
import io
import json
from pathlib import Path

import torch


d = Path("/mnt/data/deploy-v1")


def load(p):
    return torch.load(p, map_location="cpu", weights_only=True)


def save(k, rows):
    with (d / k).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def placement(e):
    p, b = e[2:4]

    def rank(x, y):
        x = x.contiguous()
        y = y.sort().values
        return (torch.searchsorted(y, x) + torch.searchsorted(y, x, right=True)).double() / (2 * len(y))

    return rank(p, b) + 1 - rank(b, p)


counts = []
for split in ["fit", "cal", "val"]:
    _, m, ids = load(d / f"{split}.pt")
    cells = m["kind"] + m["width"].float().log2().long() * 5 + m["band"] * 20 + 60 * m["boundary"]
    for c, n in enumerate(cells.bincount().tolist()):
        counts.append(
            dict(
                split=split,
                kind=c % 5,
                width=2 ** (c // 5 % 4),
                strength=[0.5, 1.5, 3][c // 20 % 3],
                boundary=c // 60,
                count=n,
            )
        )
save("cells.csv", counts)
rows = []
for name in "AJ":
    root = d / name
    ev = load(root / "effects.pt")
    for h in range(6):
        g = load(root / f"global{h}.pt")[0]
        s = load(root / f"signal-H{h}.pt")
        buf = io.BytesIO()
        torch.save(g, buf)
        for i in range(1, 5):
            k = f"F{i}"
            delta = 100 * (placement(ev[f"H{h}", k]) - placement(ev["H0", k]))
            mu = delta.mean().item() / 2
            half = 1.96 * delta.std().item() / len(delta) ** 0.5
            rows.append(
                dict(
                    model=name,
                    head=f"H{h}",
                    exit=i,
                    dense_delta=mu,
                    lower=mu - half,
                    upper=mu + half,
                    global_bytes=buf.tell(),
                    dense_bytes=(root / f"signal-H{h}.pt").stat().st_size,
                    dense_params=sum(x.numel() for x in s.values()),
                )
            )
save("paired_heads.csv", rows)
front = list(csv.DictReader((d / "frontier.csv").open()))
assert len(front) == 162
rows = []
for batch in ["1", "32", "512"]:
    for model in "AJT":
        for key in ["us", "replay_us"]:
            for margin in [0.3, 0.5]:
                valid = [
                    r
                    for r in front
                    if r["batch"] == batch
                    and r["model"] == model
                    and r[key]
                    and float(r["avg"]) >= 92.92 - margin - 1e-5
                ]
                if valid:
                    v = min(valid, key=lambda r: float(r[key]))
                    rows.append(
                        dict(
                            model=model,
                            batch=batch,
                            path=key,
                            margin=margin,
                            policy=v["policy"],
                            accuracy=v["avg"],
                            us=v[key],
                        )
                    )
save("best.csv", rows)
for r in rows:
    if r["batch"] == "32" and r["margin"] == 0.3:
        print(r)
print("Max route differences", max(int(r["mismatches"]) for r in front if r["mismatches"]))
print(json.loads((d / "J/anchors.json").read_text()))
