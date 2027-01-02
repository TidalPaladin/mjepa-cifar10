"""Matched independent exit probes, fixed full-depth head and token-level routing."""

import copy
import csv
import json
import sys
from pathlib import Path

import torch
from common import dataset, ids, load, pool, root
from models import build, location
from probe import fit, spatial


dest = Path(__file__).parent


def trace(m, x, idx=None):
    with torch.autocast("cuda", torch.bfloat16):
        outs = m.forward_iterations(x, patch_indices=idx)
    return torch.stack([torch.cat([v.dense_features[:, :1], v.visual_tokens], 1).bfloat16() for v in outs])


def vectors(z):
    return torch.cat((pool(z), z[:, :, 1:].float().mean(2), z[:, :, 0].float()), 0)


def capture(m, x, arm, idx=None):
    if arm == "j":
        return trace(m, x), None
    b = m.get_block(3 if arm == "choice" else 5).mlp
    routes = []

    def save(mod, args, logits):
        p = logits.float().softmax(-1)
        _, order = b.select(p)
        a = torch.zeros(4, len(order), device=x.device, dtype=torch.bool)
        a.scatter_(1, order.reshape(4, -1), True)
        routes.append(a.T.view(len(x), -1, 4))

    with b.router.register_forward_hook(save):
        z = trace(m, x, idx)
    assert len(routes) == (1 if arm == "choice" else 4)
    return z, torch.stack(routes)


def compare(a, b):
    return dict(exact=(a == b).all(-1).float().mean().item(), iou=((a & b).sum() / (a | b).sum()).item())


@torch.no_grad()
def evaluate(arm):
    torch.manual_seed(137)
    m = build(arm, True).cuda().eval().requires_grad_(False)
    ds = dataset()
    val = list(ds.indices)
    assert not set(ids) & set(val) and len(ids) == 45000 and len(val) == 5000

    def batch(ii):
        return torch.stack([ds.dataset[int(i)][0] for i in ii]).cuda()

    y = load(root / "labels.pt")
    tx = torch.cat([vectors(trace(m, batch(ids[i : i + 500]))) for i in range(0, 40000, 500)], 1)
    u, w = fit(tx, y[:40000])
    assert w.isfinite().all()
    print(arm, "fit", flush=True)
    student = copy.deepcopy(m)
    student.load_state_dict(
        torch.load(location(arm) / "checkpoint.pt", map_location="cpu", mmap=True, weights_only=True)["backbone"]
    )
    outputs = []
    sp = []
    routes = []
    masked = []
    online = []
    mirrored = []
    indices = []
    torch.manual_seed(538)
    for start in range(0, 5000, 250):
        x = batch(val[start : start + 250])
        z, a = capture(m, x, arm)
        flip, f = capture(m, x.flip(-1), arm)
        outputs.append(vectors(z))
        sp.append(torch.stack([spatial(i[:, 1:], j[:, 1:]) for i, j in zip(z, flip, strict=True)]))
        if start == 0:
            with torch.autocast("cuda", torch.bfloat16):
                for i in range(4):
                    single = m(x, iterations=i + 1)
                    torch.testing.assert_close(z[i, :, 1:], single.visual_tokens.bfloat16(), atol=0.01, rtol=0.01)
        if arm == "j":
            continue
        routes.append(a)
        mirrored.append(f)
        idx = m.create_mask(x, 0.5, 2, roll=True).nonzero()[:, 1].view(len(x), 32)
        _, small = capture(m, x, arm, idx)
        masked.append(small)
        indices.append(idx)
        _, s = capture(student, x, arm, idx)
        online.append(s)
    v = torch.cat(outputs, 1)
    preds = ((v - u) @ w).argmax(-1)
    fixed = ((v[:4] - u[3]) @ w[3]).argmax(-1)
    acc = (preds == y[45000:]).float().mean(1) * 100
    fx = (fixed == y[45000:]).float().mean(1) * 100
    raw = torch.cat(sp, 2)
    mirror = raw.mean(2)
    records = []
    for i in range(4):
        records.append(
            dict(
                arm=arm,
                exit=i + 1,
                combined=acc[i].item(),
                visual=acc[4 + i].item(),
                cls=acc[8 + i].item(),
                fixed=fx[i].item(),
                mirror=100 * mirror[i, 0].item(),
                margin=mirror[i, 1].item(),
            )
        )
    if arm != "j":
        aa, ff, ss, oo = [torch.cat(group, 1) for group in (routes, mirrored, masked, online)]
        summary = []
        for i, bank in enumerate(aa):
            rec = {}
            for key, t in [("cls", bank[:, :1]), ("registers", bank[:, 1:8]), ("visual", bank[:, 8:])]:
                n = t.sum(-1)
                rec[key] = dict(
                    miss=(n == 0).float().mean().item(),
                    multiple=(n > 1).float().mean().item(),
                    mean=n.float().mean().item(),
                    shares=t.float().mean((0, 1)).tolist(),
                )
            a = bank[:, 8:]
            f = ff[i, :, 8:].reshape(5000, 8, 8, -1).flip(2).reshape_as(a)
            rec["mirror"] = compare(a, f)
            rec["unrelated"] = compare(a, f.roll(1, 0))
            full = a.gather(1, torch.cat(indices)[:, :, None].expand(-1, -1, 4))
            rec["masked"] = compare(full, ss[i, :, 8:])
            rec["online"] = compare(full, oo[i, :, 8:])
            if i:
                rec["previous_visual"] = compare(a, aa[i - 1, :, 8:])
            if arm == "core":
                rec["never_selected_visual"] = (~aa[: i + 1, :, 8:].any(-1).any(0)).float().mean().item()
            summary.append(rec)
        (dest / f"{arm}.json").write_text(json.dumps(summary, indent=2))
    print(records[-1], flush=True)
    with (dest / f"{arm}.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    torch.save(dict(preds=preds.cpu(), u=u.cpu(), w=w.cpu(), y=y[45000:].cpu(), spatial=raw.cpu()), dest / f"{arm}.pt")


for arm in sys.argv[2:]:
    evaluate(arm)
