"""Check alignment invariants and dataset-independent controls."""

import torch
from age import bundle, cal, correct, counts, design, methods, sparse
from core import paths
from schedule import budget


def main():
    torch.manual_seed(137)
    maps = bundle()
    assert len(set(sparse)) == 6 and set(sparse).isdisjoint(cal)
    for grid in [8, 14, 16]:
        n = grid * grid
        z = torch.randn(5, n, 384, device="cuda")
        idx = torch.rand(5, n, device="cuda").argsort(1)
        for path in paths:
            sizes = budget(path, n)
            hist = [idx[:, :k] for k in sizes]
            age = counts(z, hist)
            ref = torch.arange(n, device="cuda")
            expected = 1 + sum((ref < k).int() for k in sizes)
            assert (age.gather(1, idx) == expected).all()
            for key in methods:
                v = correct(z, hist, path, maps, key)
                assert v.isfinite().all()
                if key in ("age", "both") or (len(path) >= 4 and "-" not in path):
                    assert torch.equal(z[age >= 4], v[age >= 4])
                if "-" not in path and len(path) >= 4:
                    assert torch.equal(v, z)
                if key in ("age", "both"):
                    for k in [1, 2, 3]:
                        if (age == k).any() and ("-" in path or len(path) < 4):
                            a, b, c = maps[k]
                            d = (z[age == k] @ a) @ b + c
                            if key == "both":
                                f = design(age, hist)
                                d *= ((f[age == k] * maps[key]).sum(-1, keepdim=True)).clamp(0, 1.5)
                            torch.testing.assert_close(v[age == k], z[age == k] + d, atol=1e-4, rtol=1e-4)
    print("All age, bypass and residual checks passed.")


main()
