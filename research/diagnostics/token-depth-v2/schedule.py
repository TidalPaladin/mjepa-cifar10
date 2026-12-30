from pathlib import Path


dest = Path("/mnt/data/token-depth-v2")
uniform = [f"uniform{i}" for i in range(1, 5)]
variants = [f"d{depth}r{p}" for depth in (2, 3, 4) for p in (250, 375, 500, 625, 750, 875)] + [
    "front",
    "linear",
    "persistent",
]
cases = [prefix + v for v in variants for prefix in ("L", "R")]
batches = [cases[i : i + 4] for i in range(0, len(cases), 4)]
batches[-1] += cases[28:30]


def budget(key, n):
    if key.startswith("uniform"):
        return (n,) * (int(key[-1]) - 1)
    if key == "parity":
        return (n, n, n)
    v = key[1:]
    if v.startswith("d"):
        out = []
        for _ in range(int(v[1]) - 1):
            n = max(1, (n * int(v[3:]) + 500) // 1000)
            out.append(n)
        return tuple(out)
    a, b, _ = {"front": (40, 12, 4), "linear": (28, 18, 10), "persistent": (20, 18, 18)}[v]
    a, b = (n * a + 32) // 64, (n * b + 32) // 64
    total = sum(budget("Ld4r500", n))
    b = max(b, (total - a + 1) // 2)
    return (a, b, total - a - b)
