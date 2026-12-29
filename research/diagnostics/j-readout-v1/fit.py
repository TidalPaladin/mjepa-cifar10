"""Only unlabeled training feature shards are accessible to the fitting loop."""

import torch
from readout import Adapter, root, shard
from torch import nn


torch.manual_seed(0)
torch.set_float32_matmul_precision("high")
data = torch.cat([shard(i) for i in range(50)], dim=1)
assert data.shape == (4, 25000, 65, 384)
cls = data[:, :, 0].float()
mean = torch.stack([z[:, 1:].mean(1, dtype=torch.float32) for z in data])
mods = nn.ModuleDict({key: nn.ModuleList([Adapter(key) for _ in range(3)]) for key in ("C", "P", "patch")}).cuda()
for i in range(3):
    for k in mods:
        m = mods[k][i]
        opt = torch.optim.AdamW(m.parameters(), lr=0.002, weight_decay=0.01, fused=True)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 30)
        for epoch in range(30):
            total = torch.zeros((), device="cuda")
            for ids in torch.randperm(25000, device="cuda").split(500):
                if k == "patch":
                    j = torch.randint(1, 65, (len(ids), 8), device="cuda")
                    x = data[i, ids[:, None], j].float()
                    y = data[3, ids[:, None], j].float()
                else:
                    x = cls[i, ids]
                    if k == "P":
                        x = torch.cat([x, mean[i, ids]], -1)
                    y = cls[3, ids]
                opt.zero_grad(set_to_none=True)
                loss = (m(x) - y).square().mean()
                loss.backward()
                opt.step()
                total += loss.detach()
            sched.step()
            if epoch in (0, 29):
                print(i, k, epoch, total.item() / 50, flush=True)
            assert torch.isfinite(total)
assert all(torch.isfinite(p).all() for p in mods.parameters())
torch.save(mods.state_dict(), root / "readouts.pt")
