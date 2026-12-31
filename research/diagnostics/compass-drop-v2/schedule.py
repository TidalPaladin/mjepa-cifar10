"""Frozen-J execution paths. Digits select the trained normalization/LayerScale slot."""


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
