"""Evaluate all budgets with identical frozen readouts. H0 expects four slots, so cycle through available paths."""

import hashlib
import json
import sys
from pathlib import Path

import fixed_metrics as metrics
import torch
import yaml
from common import base, dataset, ids, load
from dense import predict
from heads import Adapter, train
from probe import fit, spatial
from torch.nn import functional as F

from scripts.pretrain import instantiate_jepa


ROOT = Path(__file__).resolve().parent
run = Path(sys.argv[2])
cfg = yaml.full_load((run / "config.yaml").read_text())
k = cfg["refinement"]["case"]
ck = torch.load(run / "checkpoint.pt", weights_only=True, map_location="cpu", mmap=True)
assert ck["epoch"] == cfg["trainer"].num_epochs - 1
m = instantiate_jepa(cfg["backbone"], cfg["jepa"], torch.device("cuda"), refinement=True).eval()
for attr, key in [("student", "backbone"), ("teacher", "teacher")]:
    net = getattr(m, attr)
    net.convert(k)
    net.load_state_dict(ck[key])
m.requires_grad_(False)
dest = ROOT / k
dest.mkdir(exist_ok=True)
ds = dataset()
order = ids[:40000] + list(ds.indices)
y = torch.tensor(ds.dataset.targets, device="cuda")[order]
labels = load(base / "A/labels.pt")
assert torch.equal(y, torch.cat([labels[:40000], labels[45000:]]))


@torch.no_grad()
def features(x):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        outputs = m.teacher.forward_iterations(x)
        return torch.stack([o.dense_features for o in outputs]).bfloat16()


def rank(x):
    x = x.float() - x.float().mean(0)
    v = torch.linalg.eigvalsh(x.T @ x).clamp_min(0)
    p = v / v.sum()
    return torch.exp(-torch.special.xlogy(p, p).sum()).item()


data = torch.stack([ds.dataset[i][0] for i in order]).cuda()
parts = []
flips = []
patches = []
for i, b in enumerate(data.split(500)):
    z = features(b).float()
    c = z[:, :, 0]
    v = z[:, :, 8:].mean(2)
    parts.append(torch.stack([c, v, (c + v) * 0.5]))
    if i >= 80:
        mirror = features(b.flip(-1))
        flips.append(torch.stack([spatial(a[:, 8:], b[:, 8:]) for a, b in zip(z, mirror, strict=True)]))
        patches.append(z[:, :, 8:])
h = torch.cat(parts, 2)
params = [fit(a[:, :40000], y[:40000]) for a in h]
hits = torch.stack([((a[:, 40000:] - u) @ w).argmax(-1) == y[40000:] for a, (u, w) in zip(h, params, strict=True)])
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    pred = torch.cat(
        [
            torch.stack(
                [m.forward_probe(o)["cls"].reshape(len(b), 10).argmax(1) for o in m.teacher.forward_iterations(b)]
            )
            for b in data[40000:].split(512)
        ],
        1,
    )
correct = pred == y[40000:]
series = [json.loads(v) for v in (run / "metrics.jsonl").read_text().splitlines()]
acc = [a["probe/validation_accuracy"] for a in series if "probe/validation_accuracy" in a][-1]
print(k, correct.float().mean(-1), acc, hits.float().mean(-1), flush=True)
assert abs(correct[-1].float().mean().item() - acc) < 0.002
info = []
for z in torch.cat(patches, 1):
    residual = z - z.mean(1, keepdim=True)
    unit = F.normalize(z, dim=-1)
    info.append(
        dict(
            rank=rank(z.flatten(0, 1)),
            centered_rank=rank(residual.flatten(0, 1)),
            centered_energy=(residual.square().sum() / z.square().sum()).item(),
            within_cos=((unit.sum(1).square().sum(-1) - 64) / (64 * 63)).mean().item(),
        )
    )
del patches, data, z, residual, unit
torch.save(
    dict(
        hits=hits.cpu(),
        online=correct.cpu(),
        mirror=torch.cat(flips, -1).cpu(),
        geometry=info,
        params=[(a.cpu(), b.cpu()) for a, b in params],
    ),
    dest / "probe.pt",
)


def extract(split, order):
    images, meta, ind = load(base / f"{split}.pt", "cpu")
    assert ind == order
    buf = torch.empty(4, 2 * len(ind), 64, 384, dtype=torch.bfloat16, device="cuda")
    for a, b in zip(buf.split(500, 1), images.flatten(0, 1).split(500), strict=True):
        z = features(b.cuda())[:, :, 8:]
        a.copy_(z[torch.arange(4, device=z.device) % len(z)])
    return buf, meta["patch"].cuda()


torch.set_float32_matmul_precision("high")
tr, mask = extract("fit", ids[:10000])
target = mask.float()
net = train(tr, torch.cat([torch.zeros_like(target), target]), 0, Adapter(0), epochs=12, bs=256)
del tr
cal = predict(net, extract("cal", ids[40000:42500])[0]).cpu()
val, mask = extract("val", order[40000:])
scores = predict(net, val).cpu()
responses = []
for a, b, t in zip(val[:, :5000].split(250, 1), val[:, 5000:].split(250, 1), mask.split(250), strict=True):
    e = (F.normalize(a.float(), dim=-1) - F.normalize(b.float(), dim=-1)).square().sum(-1)
    responses.append((e * t).sum(-1) / e.sum(-1))
response = torch.cat(responses, 1).cpu()
assert response.isfinite().all()
raw = load(base / "A/signal.pt", "cpu")[0]["raw"]
torch.save(({"H0": [cal, scores], "raw": raw}, {"cal": {}, "val": {}}), dest / "signal.pt")
torch.save(dict(head=net.cpu().state_dict(), response=response), dest / "head.pt")
metrics.root = dest
metrics.main()
with (run / "checkpoint.pt").open("rb") as f:
    sha = hashlib.file_digest(f, "sha256").hexdigest()
(dest / "done.json").write_text(json.dumps(dict(run=str(run), sha=sha, case=k, budgets=len(info))))
