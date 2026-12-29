"""Check transforms and saved image-level predictions without fitting any parameters."""

import torch
from maps import methods, old, out, project


def get(p):
    return torch.load(p, weights_only=True, map_location="cpu")


weights = get(out / "weights.pt")
data = get(out / "paired.pt")
x = torch.randn(16, 768, generator=torch.Generator().manual_seed(0))
for i in range(4):
    for k in methods:
        z = project(x, i, k, weights)
        assert z.shape == (16, 768 if k == "concat" else 384)
        assert torch.isfinite(z).all()
    a, b = x.chunk(2, 1)
    torch.testing.assert_close(project(x, i, "average", weights), (a + b) / 2)
    if i == 3:
        for k in ["rank64", "ridge"]:
            assert torch.equal(project(x, i, k, weights), a)
    # An orthogonal rotation and translation preserve pairwise distances.
    raw = project(x, i, "pca", weights)
    rotated = project(x, i, "rotate", weights)
    torch.testing.assert_close(torch.cdist(raw, raw), torch.cdist(rotated, rotated), rtol=1e-5, atol=1e-5)
for key, k in data:
    assert torch.equal(data[key, "pca"]["accuracy"], data[key, "rotate"]["accuracy"])
    if key.startswith("I") or key.startswith("S"):
        counts = get(old / "counts.pt")[key]
        expected = torch.stack([data["F" + str(j), k]["accuracy"] for j in range(1, 5)])
        assert torch.equal(expected[counts - 1, torch.arange(5000)], data[key, k]["accuracy"])
print("All widths, rotations, final identities and adaptive replays verified.")
