"""Additional raw-image capacity control. No backbone features or paired negatives at inference."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from common import base, load


torch.manual_seed(932)
x, info, _ = load(base / "fit.pt")
target = info["patch"].float()
target = torch.cat([torch.zeros_like(target), target])
x = x.flatten(0, 1).contiguous(memory_format=torch.channels_last)
net = (
    nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1),
        nn.BatchNorm2d(32),
        nn.SiLU(),
        nn.Conv2d(32, 32, 3, padding=1),
        nn.BatchNorm2d(32),
        nn.SiLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 48, 3, padding=1),
        nn.BatchNorm2d(48),
        nn.SiLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(48, 1, 1),
        nn.Flatten(),
    )
    .cuda()
    .to(memory_format=torch.channels_last)
)
opt = torch.optim.AdamW(net.parameters(), lr=0.002, fused=True)
for epoch in range(12):
    opt.param_groups[0]["lr"] = 0.002 * (1 - epoch / 12)
    for ii in torch.randperm(len(x), device="cuda").split(256):
        with torch.autocast("cuda", torch.bfloat16):
            loss = F.binary_cross_entropy_with_logits(net(x[ii]), target[ii], pos_weight=x.new_tensor(12.0))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    assert torch.isfinite(loss)
net.eval()
with torch.inference_mode():
    batch = []
    for split in ("cal", "val"):
        x, info, _ = load(base / f"{split}.pt")
        batch.append(torch.cat([net(b) for b in x.flatten(0, 1).split(256)]).unsqueeze(0).cpu())
    torch.save((net.state_dict(), batch), base / "local.pt")
