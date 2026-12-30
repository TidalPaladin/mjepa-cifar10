"""Label-free fit from J's unmasked training images. No task targets."""

from pathlib import Path

import torch
from common import load, name, root
from torch import nn
from torch.nn import functional as F


assert name == "J"
dest = Path("/mnt/data/token-depth-v1")


def router():
    return nn.Sequential(nn.Linear(384, 64), nn.SiLU(), nn.Linear(64, 1)).cuda()


def data(i):
    z = F.normalize(load(root / f"cache-{i:02}.pt")[:, :, 1:].float(), dim=-1)
    c = (z * z[-1:]).sum(-1)
    return z[:-1] * 384**0.5, c.diff(dim=0)


if __name__ == "__main__":
    import sys

    linear = "linear" in sys.argv
    torch.manual_seed(111)
    torch.set_float32_matmul_precision("high")
    rows = [data(i) for i in range(10)]
    x, y = (torch.cat(t, 1) for t in zip(*rows))
    v, w = data(80)
    state = []
    lines = ["stage,all_mean_gain,top_half_mean_gain,within_image_correlation"]
    for i in range(3):
        net = nn.Linear(384, 1).cuda() if linear else router()
        opt = torch.optim.AdamW(net.parameters(), lr=0.003)
        a = x[i].flatten(0, 1)
        b = ((y[i] - y[i].mean()) / y[i].std()).flatten()
        for _ in range(8):
            for idx in torch.randperm(len(a), device="cuda").split(2048):
                loss = F.mse_loss(net(a[idx]).flatten(), b[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            p = net(v[i]).squeeze(-1)
            t = w[i]
            corr = F.cosine_similarity(p - p.mean(1, True), t - t.mean(1, True)).mean()
            lines.append(f"{i + 1},{t.mean().item()},{t.gather(1, p.topk(32).indices).mean().item()},{corr.item()}")
            state.append(net.cpu().state_dict())
    print(*lines, sep="\n")
    (dest / ("linear-calibration.csv" if linear else "calibration.csv")).write_text("\n".join(lines) + "\n")
    torch.save(state, dest / ("linear.pt" if linear else "router.pt"))
