"""Evaluate routed J with the standard frozen probes and matched synthetic pairs."""

import hashlib
import json
import sys
from pathlib import Path

import fixed_metrics as metrics
import torch
from common import base, dataset, ids, load, pool, runs
from dense import predict
from heads import Adapter, train
from probe import fit, spatial
from routed import Engine
from schedule import batches, dest
from torch.nn import functional as F


assert sys.argv[1] == "J"
case = int(sys.argv[2])
plans = batches[case]
dest = dest / f"group-{case}"
dest.mkdir(exist_ok=True)
p = Path(runs["J"]) / "checkpoint.pt"
with p.open("rb") as f:
    sha = hashlib.file_digest(f, "sha256").hexdigest()
assert sha == json.loads(Path("/mnt/data/compass-gram-v1/J/summary.json").read_text())["sha"]
e = Engine()
ds = dataset()
order = ids + list(ds.indices)
y = torch.tensor(ds.dataset.targets, device="cuda")[order]
assert torch.equal(y, load(base / "J/labels.pt"))


@torch.no_grad()
def features(batch, offset, record=False):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h, r = e.start(batch.cuda())
        noise = torch.rand(
            len(h), 64, device="cuda", generator=torch.Generator(device="cuda").manual_seed(143 + offset)
        )
        out = []
        selected = []
        for k in plans:
            z, hist = e.run(h, r, k, noise)
            out.append(z.bfloat16())
            if record:
                selected.append(
                    torch.stack(
                        [
                            torch.zeros_like(noise, dtype=torch.bool).scatter_(1, v, True)
                            for v in (hist + [hist[-1][:, :0]] * (3 - len(hist)))
                        ]
                    )
                )
        if record:
            history.append(torch.stack(selected).cpu())
        return torch.stack(out)


history = []
xx = []
flip = []
for j in range(0, len(order), 500):
    if j % 5000 == 0:
        print(j, flush=True)
    x = torch.stack([ds.dataset[int(i)][0] for i in order[j : j + 500]])
    z = features(x, j, j >= 45000).float()
    xx.append(torch.stack([z[:, :, 0], z[:, :, 1:].mean(2), pool(z)]))
    if j >= 45000:
        rev = features(x.flip(-1), j, True).float()
        flip.append(torch.stack([spatial(a[:, 1:], b[:, 1:]) for a, b in zip(z, rev)]))
torch.save(torch.stack(history, 2), dest / "flip_masks.pt")
pooled = torch.cat(xx, 2)
params = [fit(v[:, :40000], y[:40000]) for v in pooled]
correct = torch.stack([((v[:, 45000:] - u) @ w).argmax(-1) == y[45000:] for v, (u, w) in zip(pooled, params)])
retrieval = torch.cat(flip, -1)
assert correct.shape == (3, 4, 5000)
print(case, "global", correct.float().mean(-1) * 100, flush=True)
masks = {}
history = []


def extract(split):
    images, info, indices = load(base / f"{split}.pt", "cpu")
    assert indices == {"fit": ids[:10000], "cal": ids[40000:42500], "val": order[45000:]}[split]
    mask = info["patch"].cuda()
    masks[split] = mask
    print(split, flush=True)
    x = torch.empty((4, 2 * len(mask), 65, 384), device="cuda", dtype=torch.bfloat16)
    for j, b in enumerate(images.flatten(0, 1).split(500)):
        x[:, 500 * j : 500 * (j + 1)] = features(b, 500 * j % len(mask), split == "val")
    return x


z = extract("fit")
cal = extract("cal")
val = extract("val")
torch.save(torch.cat(history, 2), dest / "history.pt")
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
