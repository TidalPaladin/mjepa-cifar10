"""Frozen dense transfer. Only evaluation heads use Oxford supervision."""

import csv

import torch
from age import bundle, correct, dest, methods
from common import load
from core import Encoder, arm, ck, paths
from eval_tokens import auc
from torch.nn import functional as F

from mjepa_cifar10.data import MEAN, STD


def data(grid):
    raw, mask, n = load(dest / "pets" / f"{grid}.pt")
    assert n == 3680 and len(raw) - n == 3669
    x = raw.float() / 255
    gen = torch.Generator().manual_seed(417)

    def rand(k):
        return torch.randint(k, (len(x),), generator=gen).cuda()

    size = 4 * grid
    cx, cy = rand(size - 8) + 4, rand(size - 8) + 4
    weak = rand(2) == 0
    width = 1.5 * (rand(2) + 1)
    yy, xx = torch.meshgrid(torch.arange(size, device="cuda"), torch.arange(size, device="cuda"), indexing="ij")
    d2 = (xx - cx[:, None, None]).square() + (yy - cy[:, None, None]).square()
    spot = torch.exp(-d2 / (2 * (width[:, None, None] / 2.355) ** 2))
    gray = x.mean(1, keepdim=True)

    def avg(a):
        return F.avg_pool2d(F.pad(a, (4,) * 4, mode="reflect"), 9, 1)

    idx = torch.arange(len(x), device="cuda")
    std = (avg(gray.square()) - avg(gray).square()).clamp_min(0).sqrt()[idx, 0, cy, cx].clamp_min(0.04)
    amplitude = torch.where(weak, 0.5, 1.5) * std * torch.where(gray[idx, 0, cy, cx] > 0.5, -1.0, 1.0)
    pos = (x + amplitude[:, None, None, None] * spot[:, None]).clamp(0, 1)
    loc = F.max_pool2d(spot[:, None], 4, 4).flatten(1) > 0.25
    assert loc.any(1).all() and (pos - x).abs().flatten(1).amax(1).gt(0).all()

    def norm(a):
        return (a - a.new_tensor(MEAN)[None, :, None, None]) / a.new_tensor(STD)[None, :, None, None]

    return norm(x), norm(pos), mask, loc, weak, n


class Ridge:
    def __init__(self):
        self.xx = torch.zeros(385, 385, device="cuda", dtype=torch.double)
        self.xy = torch.zeros(385, device="cuda", dtype=torch.double)

    def add(self, x, pos, neg):
        a = F.pad(x.flatten(0, 1), (0, 1), value=1.0)
        self.xx += a.T @ (a * (pos + neg).reshape(-1, 1))
        self.xy += a.T @ (pos - neg).flatten()

    def fit(self):
        eye = torch.eye(385, device="cuda")
        eye[-1, -1] = 0
        return torch.linalg.solve(self.xx + 0.01 * self.xx.diag()[:-1].mean() * eye, self.xy).float()


def encode(e, x, path):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        z, hist = e.run(*e.start(x), path)
    return z[:, 8:].bfloat16().float(), hist


def train(e, x, pos, mask, loc, n):
    seg, det = Ridge(), Ridge()

    def block(y):
        return F.avg_pool2d(y.float()[:, None], 4, 4).flatten(1)

    for ii in torch.arange(n).split(128):
        a, b = encode(e, torch.cat((x[ii], pos[ii])), "1234")[0].chunk(2)
        seg.add(a, block(mask[ii] == 1), block(mask[ii] == 2))
        det.add(a, torch.zeros_like(loc[ii], dtype=torch.float), torch.ones_like(loc[ii], dtype=torch.float))
        det.add(b, 12 * loc[ii].float(), (~loc[ii]).float())
    return torch.stack((seg.fit(), det.fit()), 1)


def evaluate(e, maps, grid):
    x, pos, mask, loc, weak, n = data(grid)
    head = train(e, x, pos, mask, loc, n)
    assert head.isfinite().all()
    torch.save(head, dest / f"{arm}-{grid}-head.pt")
    x, pos, mask, loc, weak = [v[n:] for v in (x, pos, mask, loc, weak)]
    mirror = torch.arange(grid * grid, device="cuda").reshape(grid, grid).flip(1).flatten()
    result = {}
    rows = []
    for path in paths:
        batches = {k: [] for k in methods}
        for ii in torch.arange(len(x)).split(96):
            z, hist = encode(e, torch.cat((x[ii], x[ii].flip(-1), pos[ii])), path)
            fg = mask[ii] == 1
            valid = mask[ii] != 3
            for key in methods:
                a, b, c = correct(z, hist, path, maps, key).chunk(3)
                logits = a @ head[:-1] + head[-1]
                seg = F.interpolate(
                    logits[:, :, 0].reshape(-1, 1, grid, grid), scale_factor=4, mode="bilinear", align_corners=False
                ).squeeze(1)
                pred = (seg > 0) & valid
                inter = (pred & fg).sum((1, 2))
                union = (pred | fg).sum((1, 2))
                point = fg.flatten(1).gather(1, seg.flatten(1).argmax(1, keepdim=True)).squeeze(1)
                other = mask[(ii + len(mask) // 2) % len(mask)]
                unrelated = other == 1
                perm_pred = (seg > 0) & (other != 3)
                perm_iou = (unrelated & perm_pred).sum((1, 2)) / (unrelated | perm_pred).sum((1, 2)).clamp_min(1)
                perm_point = unrelated.flatten(1).gather(1, seg.flatten(1).argmax(1, keepdim=True)).squeeze(1)
                af, bf = F.normalize(a, dim=-1), F.normalize(b, dim=-1)
                flip = ((af @ bf.mT).argmax(-1) == mirror).float().mean(1)
                margin = (af * (bf[:, mirror] - bf.roll(1, 0)[:, mirror])).sum(-1).mean(1)
                neg = logits[:, :, 1].amax(1)
                peak, where = (c @ head[:-1, 1] + head[-1, 1]).max(1)
                hit = loc[ii].gather(1, where[:, None]).squeeze(1)
                batches[key].append(
                    torch.stack([inter, union, point, flip, margin, neg, peak, hit, perm_iou, perm_point])
                )
        for key in methods:
            v = torch.cat(batches[key], 1)
            assert v.isfinite().all()
            inter, union, point, flip, margin, neg, peak, hit, perm_iou, perm_point = v
            result[path, key] = v.cpu()

            def pct(t):
                return round(100 * t.double().mean().item(), 5)

            rows.append(
                dict(
                    arm=arm,
                    grid=grid,
                    path=path,
                    method=key,
                    iou=pct(inter / union.clamp_min(1)),
                    micro_iou=100 * (inter.sum() / union.sum()).item(),
                    point=pct(point),
                    perm_iou=pct(perm_iou),
                    perm_point=pct(perm_point),
                    mirror=pct(flip),
                    margin=margin.mean().item(),
                    spot=pct(hit),
                    weak=pct(hit[weak]),
                    auroc=auc(peak, neg),
                    weak_auc=auc(peak[weak], neg[weak]),
                    tpr5=pct(peak > neg.quantile(0.95)),
                    weak_tpr5=pct(peak[weak] > neg.quantile(0.95)),
                )
            )
        print(grid, path, round(rows[-1]["iou"], 2), round(rows[-1]["spot"], 2))
        with (dest / f"{arm}-{grid}.csv").open("w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    torch.save(dict(results=result, weak=weak.cpu()), dest / f"{arm}-{grid}-outcomes.pt")


@torch.no_grad()
def main():
    maps = bundle()
    e = Encoder(ck)
    for grid in (14, 16):
        evaluate(e, maps, grid)


if __name__ == "__main__":
    main()
