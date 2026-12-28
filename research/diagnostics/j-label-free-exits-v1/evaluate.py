"""Labels enter only to fit evaluation readouts and report validation outcomes."""

import csv
import json
import sys

import torch
from bench import infer, load
from cache import dataset, model, root, run
from policy import adapt, err, local, norm
from torch.nn import functional as F


def fit(x, y):
    mu = x.mean(0)
    a = (x - mu).double()
    cov = a.T @ a / len(x)
    w = torch.linalg.solve(
        cov + torch.eye(384, device="cuda") * 0.01 * cov.diagonal().mean(), a.T @ F.one_hot(y, 10).double() / len(x)
    )
    return lambda z: ((z - mu).double() @ w).argmax(1)


def read(k, dest=root):
    return torch.load(dest / f"val-{k}.pt", weights_only=True, map_location="cuda")


def pct(t):
    return round(100 * t.double().mean().item(), 5)


@torch.inference_mode()
def main(*, dest=root, load=load, infer=infer):
    m = model()
    args = load()
    val = dataset()
    sup = args[2]
    ids = json.loads((root / "indices.json").read_text())
    assert len(set(ids)) == 45000 and not set(ids) & set(val.indices)
    trainlabels = torch.tensor(val.dataset.targets, device="cuda")[ids]
    tc = []
    tp = []
    for j in range(90):
        z = torch.load(root / f"cache-{j:02}.pt", weights_only=True, map_location="cuda")[3].float()
        tc.append(z[:, 0])
        tp.append(z[:, 1:].mean(1))
    cls = fit(torch.cat(tc), trainlabels)
    visual = fit(torch.cat(tp), trainlabels)
    x, y = zip(*val)
    images = torch.stack(x).cuda()
    labels = torch.tensor(y, device="cuda")
    ck = torch.load(run / "checkpoint.pt", map_location="cpu", mmap=True, weights_only=True)
    m.heads.load_state_dict({k.removeprefix("heads."): v for k, v in ck["backbone"].items() if k.startswith("heads.")})

    def classify(x):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            a = m.forward_iterations(x)
            last = m.get_head("cls")(a[-1].cls_tokens[:, 0]).reshape(len(x), 10).argmax(-1)
        return torch.stack(
            [((f.cls_tokens[:, 0].float() - sup["mu"][i]) @ sup["w"][i]).argmax(1) for i, f in enumerate(a[:3])]
            + [last]
        )

    allpred = torch.cat([classify(x) for x in images.split(512)], 1)
    reference, _ = read("A", dest)
    mirrored = torch.arange(64, device="cuda").view(8, 8).flip(1).flatten()
    outputs = {}
    rows = []
    control = "--control" in sys.argv

    def align(x, counts):
        for i, q in enumerate(args[0]):
            mask = counts == i + 1
            x[mask] = adapt(x[mask], q)
        return x

    for k in args[-1]:
        if control and k[0] not in "BCS":
            continue
        z, c = read(k, dest)
        flip = [infer(m, b.flip(-1), k, args) for b in images.split(512)]
        f = torch.cat([v for v, _ in flip])
        fc = torch.cat([u for _, u in flip])
        if control:
            z = align(z, c)
            f = align(f, fc)
        a = norm(z[:, 1:])
        b = norm(f[:, 1:])
        matches = ((a @ b.transpose(1, 2)).argmax(-1) == mirrored).float().mean(1)
        gap = (a * (b[:, mirrored] - b.roll(1, 0)[:, mirrored])).sum(-1).mean(1)
        e = err(z, reference)
        edges = (local(z[:, 1:]) - local(reference[:, 1:])).abs().mean((1, 2))
        pr = allpred[c - 1, torch.arange(len(c), device="cuda")]
        metrics = dict(
            cls=(cls(z[:, 0]) == labels),
            visual=(visual(z[:, 1:].mean(1)) == labels),
            routed=(pr == labels),
            flip=matches,
        )
        outputs[k] = {name: t.cpu() for name, t in metrics.items()}
        outputs[k].update(count=c.cpu(), gap=gap.cpu(), err=e.cpu(), edges=edges.cpu())
        row = dict(
            key=k,
            **{s: pct(t) for s, t in metrics.items()},
            gap=gap.mean().item(),
            flip_exit_change=pct(c != fc),
            cls_err=e[:, 0].mean().item(),
            patch_err=e[:, 1:].mean().item(),
            patch_p95=e[:, 1:].quantile(0.95).item(),
            patch_max=e[:, 1:].max().item(),
            local_err=edges.mean().item(),
        )
        rows.append(row)
        print(k, row["routed"], row["cls"], row["visual"], row["flip"], flush=True)
    torch.save(outputs, dest / ("control.pt" if control else "paired.pt"))
    with (dest / ("control.csv" if control else "scores.csv")).open("w") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
