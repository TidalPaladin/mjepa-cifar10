"""Advance only the teacher against the unchanged pretrained student for one epoch."""

import torch
from common import dataset
from refine import restore


m = restore()
ds = dataset()
x = torch.stack([a for a, _ in ds]).cuda()
y = torch.tensor(ds.dataset.targets, device="cuda")[list(ds.indices)]


@torch.no_grad()
def assess(net):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred = torch.cat([m.forward_probe(net(t))["cls"].reshape(-1, 10).argmax(1) for t in x.split(512)])
    return (pred == y).sum().item() / 50


print("student", assess(m.student), "teacher", assess(m.teacher), flush=True)
for i in range(43):
    m.update_teacher(i, 43)
print("zero rate", assess(m.teacher), flush=True)
