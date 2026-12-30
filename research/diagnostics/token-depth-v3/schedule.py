"""Frozen-J execution paths. Digits select the trained normalization/LayerScale slot."""

from pathlib import Path


dest = Path("/mnt/data/token-depth-v3")
paths = [
    "1",
    "12",
    "13",
    "14",
    "123",
    "124",
    "134",
    "1234",
    "12344",
    "123444",
    "12344444",
    "12334",
    "123334",
    "12333334",
]
rates = [250, 375, 500, 625, 750, 875]
cases = (
    paths
    + [f"{p}-{r}" for p in ["12", "123", "1234"] for r in rates]
    + [f"{p}-{r}" for p in ["14", "124", "134", "12344", "123444", "12334", "123334"] for r in (500, 750)]
    + ["1234-front", "1234-persistent", "1234-late", "1234-flat", "1234-early", "1234-125", "1234-950"]
)
anchors = ["12", "1234", "1234-500"]
timed = paths[:10] + [
    "12334",
    "123334",
    "123-750",
    "1234-500",
    "124-750",
    "134-750",
    "12344-500",
    "12334-500",
    "1234-late",
    "1234-early",
]


def budget(key, n):
    p, _, r = key.partition("-")
    if not r:
        return (n,) * (len(p) - 1)
    if r.isnumeric():
        out = []
        for _ in p[1:]:
            n = max(1, (n * int(r) + 500) // 1000)
            out.append(n)
        return tuple(out)
    a = {
        "front": (40, 12, 4),
        "persistent": (20, 18, 18),
        "late": (64, 48, 16),
        "flat": (32, 32, 32),
        "early": (48, 48, 32),
    }[r]
    return tuple((n * i + 32) // 64 for i in a)
