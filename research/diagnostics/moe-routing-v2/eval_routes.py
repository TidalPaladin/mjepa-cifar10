"""Frozen ridge probes on a fixed split and counterfactual routing on the same weights."""

import copy
import csv
import json
import sys
from contextlib import ExitStack
from pathlib import Path

import torch
from common import dataset, ids, load, pool, root
from models import build
from probe import fit, spatial

from mjepa_cifar10.routing import ExpertChoice, ReuseViT


dest = Path(__file__).parent


def toggle(m, arm, alternate):
    if isinstance(m, ReuseViT):
        m.reuse = (arm == "reuse") != alternate
    elif arm == "choice":
        m.get_block(3).mlp.batch_choice = alternate


def features(m, x, idx=None):
    with torch.autocast("cuda", torch.bfloat16):
        out = m.forward_iterations(x, patch_indices=idx)
    return torch.stack([torch.cat([z.dense_features[:, :1], z.visual_tokens], 1).bfloat16() for z in out])


def assignment(bank, logits, b):
    p = logits.view(b, -1, bank.count).float().softmax(-1)
    if isinstance(bank, ExpertChoice):
        _, idx = bank.select(p)
        mask = torch.zeros(bank.count, b * p.size(1), device=p.device, dtype=torch.bool)
        mask.scatter_(1, idx.view(bank.count, -1), True)
        return mask.T.reshape(b, -1, bank.count)
    return torch.nn.functional.one_hot(p.argmax(-1), bank.count).bool()


def capture(m, x, idx=None):
    vals = [[], []] if isinstance(m, ReuseViT) else [[]]

    def save(i, bank):
        def hook(mod, args, out):
            vals[i].append(assignment(bank, out, len(x)))

        return hook

    with ExitStack() as stack:
        for i, pos in enumerate([4, 5] if isinstance(m, ReuseViT) else [3]):
            bank = m.get_block(pos).mlp
            stack.enter_context(bank.router.register_forward_hook(save(i, bank)))
        z = features(m, x, idx)
    return z, torch.stack([torch.stack(v) for v in vals])


def vec(z):
    return torch.cat([pool(z), z[:, :, 1:].float().mean(2), z[:, :, 0].float()], 0)


@torch.no_grad()
def evaluate(arm):
    torch.manual_seed(137)
    m = build(arm, True).eval().requires_grad_(False).cuda()
    ds = dataset()
    val = list(ds.indices)
    assert not set(ids) & set(val) and len(ids) == 45000 and len(val) == 5000

    def batch(ii):
        return torch.stack([ds.dataset[int(i)][0] for i in ii]).cuda()

    y = load(root / "labels.pt")
    train = torch.cat([vec(features(m, batch(ids[i : i + 500]))) for i in range(0, 40000, 500)], 1)
    u, w = fit(train, y[:40000])
    assert torch.isfinite(w).all()
    print(arm, "fit", flush=True)
    student = None
    if arm in ("choice", "reuse"):
        student = copy.deepcopy(m)
        ck = Path("logs/research/moe-routing-v2/runs") / f"pretrain-{arm}-seed0" / "checkpoint.pt"
        student.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True, mmap=True)["backbone"])
        student.eval()
    records = []
    predictions = {}
    for alt in [False] if arm == "m3" else [False, True]:
        toggle(m, arm, alt)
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
            z, a = capture(m, x)
            flip, f = capture(m, x.flip(-1))
            routes.append(a)
            mirrored.append(f)
            outputs.append(vec(z))
            sp.append(torch.stack([spatial(i[:, 1:], j[:, 1:]) for i, j in zip(z, flip, strict=True)]))
            if not alt:
                idx = m.create_mask(x, 0.5, 2, roll=True).nonzero()[:, 1].view(len(x), 32)
                _, small = capture(m, x, idx)
                masked.append(small)
                indices.append(idx)
                if student is not None:
                    _, s = capture(student, x, idx)
                    online.append(s)
        v = torch.cat(outputs, 1)
        preds = ((v - u) @ w).argmax(-1)
        fixed = ((v[:4] - u[3]) @ w[3]).argmax(-1)
        predictions[str(alt)] = preds.cpu()
        acc = (preds == y[45000:]).float().mean(1) * 100
        fx = (fixed == y[45000:]).float().mean(1) * 100
        mirror = torch.cat(sp, 2).mean(2)
        for i in range(4):
            records.append(
                dict(
                    arm=arm,
                    alternate=alt,
                    exit=i + 1,
                    combined=acc[i].item(),
                    visual=acc[4 + i].item(),
                    cls=acc[8 + i].item(),
                    fixed=fx[i].item(),
                    mirror=100 * mirror[i, 0].item(),
                    margin=mirror[i, 1].item(),
                )
            )
        aa = torch.cat(routes, 2)
        ff = torch.cat(mirrored, 2)
        summary = []

        def agreement(a, b):
            return dict(
                exact=(a == b).all(-1).float().mean().item(),
                intersection_over_union=((a & b).sum() / (a | b).sum()).item(),
            )

        for i, bank in enumerate(aa):
            rec = {}
            for key, t in [("cls", bank[0, :, :1]), ("registers", bank[0, :, 1:8]), ("visual", bank[0, :, 8:])]:
                n = t.sum(-1)
                rec[key] = dict(
                    miss=(n == 0).float().mean().item(),
                    multiple=(n > 1).float().mean().item(),
                    mean=n.float().mean().item(),
                    shares=t.float().mean((0, 1)).tolist(),
                )
            a = bank[0, :, 8:]
            f = ff[i, 0, :, 8:].reshape(5000, 8, 8, -1).flip(2).reshape_as(a)
            rec["mirror"] = agreement(a, f)
            rec["unrelated"] = agreement(a, f.roll(1, 0))
            rec["calls"] = len(bank)
            if len(bank) > 1:
                rec["churn"] = [
                    (s != t).any(-1).float().mean().item() for s, t in zip(bank[:-1], bank[1:], strict=True)
                ]
                rec["vis4_change"] = (bank[0] != bank[-1]).any(-1).float().mean().item()
            if not alt:
                full = a.gather(1, torch.cat(indices)[:, :, None].expand(-1, -1, a.size(2)))
                rec["masked"] = agreement(full, torch.cat(masked, 2)[i, 0, :, 8:])
                if online:
                    rec["online"] = agreement(full, torch.cat(online, 2)[i, 0, :, 8:])
            summary.append(rec)
        (dest / f"{arm}-{int(alt)}.json").write_text(json.dumps(summary, indent=2))
        print(records[-1], flush=True)
    with (dest / f"{arm}.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    torch.save(dict(predictions=predictions, u=u.cpu(), w=w.cpu(), y=y[45000:].cpu()), dest / f"{arm}.pt")


for key in sys.argv[2:]:
    evaluate(key)
