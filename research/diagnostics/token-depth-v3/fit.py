"""One frozen downstream readout per training mixture, one embedding per image."""

import torch
from schedule import dest
from torch.nn import functional as F


def fit(x, y):
    x = x.double()
    u = x.mean(0, keepdim=True)
    x = x - u
    c = x.T @ x
    w = torch.linalg.solve(c + 0.01 * c.diagonal().mean() * torch.eye(384), x.T @ F.one_hot(y, 10).double())
    return u.float(), w.float()


x = torch.load("/mnt/data/deploy-v1/J/pooled.pt", weights_only=True, map_location="cpu", mmap=True)[2, :, :40000]
y = torch.load("/mnt/data/deploy-v1/J/labels.pt", weights_only=True, map_location="cpu")[:40000]
gen = torch.Generator().manual_seed(137)
out = {}
for name, visits in [("ends", [1, 3]), ("all", [0, 1, 2, 3]), ("late", [2, 3]), ("native", [3])]:
    choice = torch.tensor(visits).repeat(40000 // len(visits))[torch.randperm(40000, generator=gen)]
    out[name] = fit(x[choice, torch.arange(40000)], y)
u, w = torch.load("/mnt/data/compass-gram-v1/J/frozen.pt", map_location="cpu", weights_only=True)["params"][2]
torch.testing.assert_close(out["native"][0], u[3])
torch.testing.assert_close(out["native"][1], w[3])
torch.save(out, dest / "mixtures.pt")
