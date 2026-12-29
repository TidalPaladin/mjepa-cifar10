"""Run after the unsupervised policy and calibration are locked."""

import json
import random
import statistics
import time

import torch
from bench import infer
from cache import dataset, model, root
from evaluate import fit
from torch.nn import functional as F


@torch.inference_mode()
def main():
    m = model()
    ds = dataset()
    ids = json.loads((root / "indices.json").read_text())
    assert len(set(ids)) == 45000 and not set(ids) & set(ds.indices)
    trainlabels = torch.tensor(ds.dataset.targets, device="cuda")[ids]
    parts = []
    for j in range(90):
        z = torch.load(root / f"cache-{j:02}.pt", map_location="cuda", weights_only=True).float()
        parts.append(torch.stack([z[:, :, 0], z[:, :, 1:].mean(2)]))
    data = torch.cat(parts, 2)
    rng = random.Random(0)
    cal = sum([rng.sample([i for i in sorted(ids) if ds.dataset.targets[i] == c], 500) for c in range(10)], [])
    select = dict(zip(ids, range(len(ids)), strict=True))
    train = [select[i] for i in sorted(set(ids) - set(cal))]
    calib = [select[i] for i in cal]
    assert len(train) == 40000 and len(calib) == 5000
    x = data[0, :, train]
    mu = x.mean(1, keepdim=True)
    z = (x - mu).double()
    cov = z.transpose(1, 2) @ z / 40000
    reg = cov.diagonal(dim1=1, dim2=2).mean(1)[:, None, None] * 0.01
    w = torch.linalg.solve(
        cov + reg * torch.eye(384, device="cuda"),
        z.transpose(1, 2) @ F.one_hot(trainlabels[train], 10).double() / 40000,
    ).float()
    scores = (data[0, :, calib] - mu) @ w
    scales = torch.logspace(-1, 2, 301, device="cuda")
    best = []
    for s in scores:
        loss = -(s[None] * scales[:, None, None]).log_softmax(-1)[:, torch.arange(5000), trainlabels[calib]].mean(-1)
        best.append(scales[loss.argmin()].item())
    conf = (scores * torch.tensor(best, device="cuda")[:, None, None]).softmax(-1).amax(-1)
    sup = dict(mu=mu[:, 0], w=w, scales=best)
    heads, params = torch.load(root / "weights.pt", map_location="cuda", weights_only=True)
    thresholds = {"A": 0, **json.loads((root / "thresholds.json").read_text())}
    for budget in (2.29, 3.08, 3.5):
        lo, hi = 0.0, 1.0
        for _ in range(38):
            t = (lo + hi) / 2
            if (1 + (conf[:3] < t).int().cumprod(0).sum(0)).float().mean() < budget:
                lo = t
            else:
                hi = t
        thresholds["S" + str(budget)] = hi
    torch.save((sup, thresholds), root / "reference-heads.pt")
    args = heads, params, sup, thresholds
    images, labels = zip(*ds)
    images = torch.stack(images).cuda()
    labels = torch.tensor(labels, device="cuda")
    mirrored = torch.arange(64, device="cuda").view(8, 8).flip(1).flatten()

    def metrics(z, f):
        a = F.normalize(z[:, 1:], dim=-1)
        b = F.normalize(f[:, 1:], dim=-1)
        return {
            "flip": ((a @ b.transpose(1, 2)).argmax(-1) == mirrored).float().mean(1),
            "gap": (a * (b[:, mirrored] - b.roll(1, 0)[:, mirrored])).sum(-1).mean(1),
        }

    def collect(b):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return torch.stack([torch.cat([f.cls_tokens, f.visual_tokens], 1).float() for f in m.forward_iterations(b)])

    fixed = torch.cat([collect(b) for b in images.split(512)], 1)
    flipped = torch.cat([collect(b.flip(-1)) for b in images.split(512)], 1)
    pred = ((fixed[:, :, 0] - mu) @ w).argmax(-1)
    avg = (data[0] + data[1]) * 0.5
    avg_pred = torch.stack(
        [fit(avg[i, train], trainlabels[train])((fixed[i, :, 0] + fixed[i, :, 1:].mean(1)) * 0.5) for i in range(4)]
    )
    results = {}
    for i in range(4):
        results[f"fixed{i + 1}"] = dict(
            average=avg_pred[i] == labels,
            cls=pred[i] == labels,
            visual=fit(data[1, i], trainlabels)(fixed[i, :, 1:].mean(1)) == labels,
            **metrics(fixed[i], flipped[i]),
        )
    del fixed, flipped
    vis = fit(data[1, 3], trainlabels)

    def route(batch, key):
        return infer(m, batch, key, args, align=key.startswith("S"))

    times = {k: [] for k in thresholds}
    for key in thresholds:
        route(images[:512], key)
    for _ in range(3):
        for key in rng.sample(list(thresholds), len(thresholds)):
            torch.cuda.synchronize()
            start = time.perf_counter()
            for b in images.split(512):
                route(b, key)
            torch.cuda.synchronize()
            times[key].append((time.perf_counter() - start) * 200)
    for key in thresholds:
        calls = []
        with (
            m.blocks[4].register_forward_pre_hook(lambda mod, inputs: calls.append(len(inputs[0]))),
            m.blocks[5].register_forward_pre_hook(lambda mod, inputs: calls.append(len(inputs[0]))),
        ):
            z, c = zip(*(route(b, key) for b in images.split(512)))
        z, c = torch.cat(z), torch.cat(c)
        assert 2 * c.sum().item() == sum(calls)
        f = torch.cat([route(b.flip(-1), key)[0] for b in images.split(512)])
        results[key] = dict(
            average=avg_pred[c - 1, torch.arange(len(c), device="cuda")] == labels,
            cls=pred[c - 1, torch.arange(len(c), device="cuda")] == labels,
            visual=vis(z[:, 1:].mean(1)) == labels,
            loops=c,
            **metrics(z, f),
        )
        del z, f
    torch.save({k: {n: v.cpu() for n, v in row.items()} for k, row in results.items()}, root / "per-image.pt")
    rows = {k: {n: v.float().mean().item() for n, v in row.items()} for k, row in results.items()}
    for key in times:
        rows[key].update(us=statistics.median(times[key]), sweeps=times[key])
    (root / "results.json").write_text(json.dumps(rows, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
