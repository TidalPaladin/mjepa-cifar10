"""Extract student and optional EMA probes from trusted study checkpoints."""

import gc
import json
import sys
from contextlib import ExitStack
from pathlib import Path

import mjepa  # noqa: F401
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Subset

from mjepa_cifar10.data import build_stratified_split_indices, get_val_dataloader


dest = Path(__file__).parent
val = get_val_dataloader([32, 32], 512, Path("/mnt/data/cifar10"), 0)
ds = val.dataset.dataset
split = build_stratified_split_indices(ds.targets)
assert tuple(val.dataset.indices) == split.validation_indices and not set(split.train_indices).intersection(
    split.validation_indices
)
train = DataLoader(Subset(ds, split.train_indices), batch_size=512, num_workers=0, pin_memory=True)


def stats(a):
    c = a - a.mean(0)
    cov = c.double().T @ c.double() / len(a)
    ev = torch.linalg.eigvalsh(cov).clamp_min(0)
    p = ev / ev.sum().clamp_min(1e-30)
    return dict(variance=ev.mean().item(), rank=(-torch.special.xlogy(p, p).sum()).exp().item(), top=p[-1].item())


def fit(a, b, y, t):
    mu = a.mean(0)
    c = (a - mu).double()
    labels = F.one_hot(y, 10).double()
    cov = c.T @ c / len(a)
    w = torch.linalg.solve(
        cov + torch.eye(cov.size(0), device="cuda") * cov.diagonal().mean().clamp_min(1e-20) * 0.01,
        c.T @ labels / len(a),
    )
    score = (b - mu).double() @ w
    centroids = (labels.T @ c) / labels.sum(0)[:, None]
    nearest = torch.cdist((b - mu).double(), centroids).argmin(1)
    return dict(
        **stats(a), ridge=score.argmax(1).eq(t).double().mean().item(), centroid=nearest.eq(t).double().mean().item()
    ), score.float().cpu()


def dense(z, f):
    u = F.normalize(z, dim=-1)
    v = F.normalize(f, dim=-1)
    n = z.size(1)
    mirror = torch.arange(64, device=z.device).view(8, 8).flip(1).flatten()
    sim = u @ v.transpose(1, 2)
    matched = (u * v[:, mirror]).sum(-1).mean()
    unrelated = (u * v.roll(1, 0)[:, mirror]).sum(-1).mean()
    return dict(
        cosine=((u.sum(1).square().sum(-1).mean() - n) / (n * (n - 1))).item(),
        energy=z.var(1, correction=0).mean().item(),
        correspondence=sim.argmax(-1).eq(mirror).float().mean().item(),
        matched=matched.item(),
        unrelated=unrelated.item(),
        gap=(matched - unrelated).item(),
        same_location=sim.diagonal(dim1=1, dim2=2).mean().item(),
        **stats(z[::5].flatten(0, 1)),
    )


@torch.inference_mode()
def evaluate(d, field):
    case = ("a" if d.name.startswith("pretrain-d-orthogonal") else d.name[9]) + ("-ema" if field == "teacher" else "")
    config = yaml.full_load((d / "config.yaml").read_text())["backbone"]
    m = config.instantiate()
    ck = torch.load(d / "checkpoint.pt", weights_only=True, mmap=True, map_location="cpu")
    m.load_state_dict(ck[field])
    m.cuda().eval()
    hidden = []
    order = []

    def grab(module, args, result):
        order.append(1)
        if len(order) == 8:
            hidden.append(result)

    def forward(x):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            last = m(x)
            assert len(order) == 12 and len(hidden) == 1
            order.clear()
            mid = F.layer_norm(hidden.pop().float(), (384,))
            return torch.stack([mid, last.dense_features.float()])

    def extract(loader, flip):
        xs = []
        vs = []
        ys = []
        zs = []
        fs = []
        for x, y in loader:
            x = x.cuda(non_blocking=True)
            h = forward(x)
            xs.append(h[:, :, 0].contiguous())
            vs.append(h[:, :, 8:].mean(2))
            ys.append(y.cuda())
            if flip:
                zs.append(h[:, :, 8:].contiguous())
                fs.append(forward(x.flip(-1))[:, :, 8:].contiguous())
        return (
            torch.cat(xs, 1),
            torch.cat(vs, 1),
            torch.cat(ys),
            torch.cat(zs, 1) if flip else None,
            torch.cat(fs, 1) if flip else None,
        )

    with ExitStack() as handles:
        for block in m.blocks:
            handles.enter_context(block.register_forward_hook(grab))
        x, v, y, _, _ = extract(train, False)
        a, b, t, z, f = extract(val, True)
    assert x.shape == (2, 45000, 384) and a.shape == (2, 5000, 384)
    scores = {"labels": t.cpu()}
    result = {}
    for i, layer in enumerate(["8", "12"]):
        c, scores[layer + "cls"] = fit(x[i], a[i], y, t)
        p, scores[layer + "mean"] = fit(v[i], b[i], y, t)
        result[layer] = dict(cls=c, visual=p, patch=dense(z[i], f[i]))
        print(case, layer, c["ridge"], p["ridge"], result[layer]["patch"]["correspondence"], flush=True)
    torch.save(scores, dest / f"{case}-scores.pt")
    (dest / f"{case}-probe.json").write_text(json.dumps(result, allow_nan=False, indent=2))


for arg in sys.argv[1:]:
    d = Path(arg)
    evaluate(d, "backbone")
    evaluate(d, "teacher")
    gc.collect()
