import torch
from common import load, root


def sample():
    rng = torch.Generator().manual_seed(7)
    choices = torch.rand(25000, 64, generator=rng).topk(4).indices
    assert choices.flatten().bincount().min() > 1200
    parts = []
    for i, idx in enumerate(choices.split(500)):
        f = load(root / f"cache-{i:02}.pt", "cpu")
        parts.append(f[:, torch.arange(500)[:, None], 1 + idx].reshape(4, -1, 384))
    torch.save(torch.cat(parts, 1), root / "patchsample.pt")


if __name__ == "__main__":
    sample()
