"""Quantify chance localization and an input-only, local contrast control."""

import csv

from age import dest
from pets_eval import auc, data
from torch.nn import functional as F

from mjepa_cifar10.data import MEAN, STD


def contrast(x, g):
    gray = (x * x.new_tensor(STD)[None, :, None, None] + x.new_tensor(MEAN)[None, :, None, None]).mean(1, keepdim=True)

    def mean(z, k):
        return F.avg_pool2d(F.pad(z, (k // 2,) * 4, mode="reflect"), k, 1)

    sigma = (mean(gray.square(), 9) - mean(gray, 9).square()).clamp_min(0).sqrt().clamp_min(0.04)
    response = (gray - mean(gray, 3)).abs() / sigma
    return F.max_pool2d(response, 4, 4).flatten(1)


rows = []
for g in (14, 16):
    x, pos, mask, loc, weak, n = data(g)
    x, pos, mask, loc, weak = [v[n:] for v in (x, pos, mask, loc, weak)]
    neg = contrast(x, g).amax(1)
    peak, where = contrast(pos, g).max(1)
    hit = loc.gather(1, where[:, None]).squeeze(1)

    def pct(t):
        return 100 * t.double().mean().item()

    rows.append(
        dict(
            grid=g,
            test=len(x),
            weak_count=int(weak.sum()),
            empty_masks=int((mask == 1).flatten(1).sum(-1).eq(0).sum()),
            uniform=pct(loc),
            weak_uniform=pct(loc[weak]),
            spot=pct(hit),
            weak=pct(hit[weak]),
            auroc=auc(peak, neg),
            weak_auc=auc(peak[weak], neg[weak]),
            weak_tpr5=pct(peak[weak] > neg.quantile(0.95)),
        )
    )
    print(rows[-1])
with (dest / "controls.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
