"""Run with J as first argument to select the common recurrent trace, then one run path."""

import hashlib
import json
import sys
from pathlib import Path

import fixed_metrics as metrics
import torch
import yaml
from common import base, dataset, ids, load, pool, trace
from dense import predict
from heads import Adapter, train
from probe import fit, spatial
from torch.nn import functional as F


assert sys.argv[1] == "J"
run = Path(sys.argv[2])
case = run.name.split("-")[1].upper()
assert case in ("J", "AB", "AC", "AD", "AE", "AF", "AG", "AH")
dest = Path("/mnt/data/compass-gram-v1") / case
dest.mkdir(exist_ok=True)
p = run / "checkpoint.pt"
with p.open("rb") as f:
    sha = hashlib.file_digest(f, "sha256").hexdigest()
ck = torch.load(p, weights_only=True, map_location="cpu", mmap=True)
assert ck["step"] == 17400 and ck["epoch"] == 399
m = yaml.full_load((run / "config.yaml").read_text())["backbone"].instantiate()
m.load_state_dict(ck["teacher"])
m.eval().requires_grad_(False).cuda()
ds = dataset()
order = ids + list(ds.indices)
y = torch.tensor(ds.dataset.targets, device="cuda")[order]
assert torch.equal(y, load(base / "J/labels.pt"))


@torch.no_grad()
def features(batch):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return trace(m, batch.cuda()).bfloat16()


xx = []
flip = []
for j in range(0, len(order), 500):
    x = torch.stack([ds.dataset[int(i)][0] for i in order[j : j + 500]])
    z = features(x).float()
    xx.append(torch.stack([z[:, :, 0], z[:, :, 1:].mean(2), pool(z)]))
    if j >= 45000:
        rev = features(x.flip(-1)).float()
        flip.append(torch.stack([spatial(a[:, 1:], b[:, 1:]) for a, b in zip(z, rev)]))
pooled = torch.cat(xx, 2)
params = [fit(v[:, :40000], y[:40000]) for v in pooled]
correct = torch.stack([((v[:, 45000:] - u) @ w).argmax(-1) == y[45000:] for v, (u, w) in zip(pooled, params)])
retrieval = torch.cat(flip, -1)
assert correct.shape == (3, 4, 5000)
print(case, "global", correct.float().mean(-1) * 100, flush=True)
masks = {}


def extract(split):
    images, info, indices = load(base / f"{split}.pt", "cpu")
    assert indices == {"fit": ids[:10000], "cal": ids[40000:42500], "val": order[45000:]}[split]
    mask = info["patch"].cuda()
    masks[split] = mask
    x = torch.empty((4, 2 * len(mask), 65, 384), device="cuda", dtype=torch.bfloat16)
    for j, b in enumerate(images.flatten(0, 1).split(500)):
        x[:, 500 * j : 500 * (j + 1)] = features(b)
    return x


z = extract("fit")
cal = extract("cal")
val = extract("val")
torch.set_float32_matmul_precision("high")
target = masks["fit"].float()
torch.manual_seed(17)
net = train(z[:, :, 1:], torch.cat([torch.zeros_like(target), target]), 0, Adapter(0), epochs=12, bs=256)
scores = [predict(net, v[:, :, 1:]).detach().cpu() for v in (cal, val)]
del z, cal
response = []
for b in range(0, 5000, 250):
    a = F.normalize(val[:, b : b + 250, 1:].float(), dim=-1)
    c = F.normalize(val[:, 5000 + b : 5250 + b, 1:].float(), dim=-1)
    energy = (a - c).square().sum(-1)
    response.append((energy * masks["val"][b : b + 250]).sum(-1) / energy.sum(-1))
response = torch.cat(response, 1)
assert response.isfinite().all()
torch.save(
    dict(
        sha=sha,
        correct=correct.cpu(),
        flip=retrieval.cpu(),
        response=response.cpu(),
        dense=net.cpu().state_dict(),
        params=[(u.cpu(), w.cpu()) for u, w in params],
    ),
    dest / "frozen.pt",
)
# Reuse unchanged pixel and sham controls. No adaptive policies enter the fixed-exit comparison.
raw = load(base / "J/signal.pt", "cpu")[0]["raw"]
torch.save(({"H0": scores, "raw": raw}, {"val": {}, "cal": {}}), dest / "signal.pt")
metrics.root = dest
metrics.main()
report = dict(
    sha=sha,
    acc=correct.float().mean(-1).tolist(),
    retrieval=retrieval.mean(-1).tolist(),
    response=response.mean(-1).tolist(),
)
(dest / "summary.json").write_text(json.dumps(report, indent=2))
