"""Measure frozen probe transfer, spatial fidelity and signal localization."""

import csv

import torch
from age import bundle as fitted
from age import correct, dest, methods
from age import previous as root
from common import base, dataset, load
from common import root as ref
from core import Encoder, arm, ck, old, paths, sha
from probe import spatial
from torch.nn import functional as F


def auc(pos, neg):
    neg = neg.sort().values
    return (
        (torch.searchsorted(neg, pos) + torch.searchsorted(neg, pos, right=True)).double().mean().item() * 50 / len(neg)
    )


@torch.no_grad()
def main():
    bundle = load(root / f"{arm}-maps.pt")
    maps = fitted()
    probes = load(root / f"{arm}-probes.pt")
    frozen = load(old / f"{arm}.pt")
    pooled = load(old / f"{arm}-unlabeled.pt")
    assert sha == bundle["sha"] == probes["sha"] == frozen["sha"]
    e = Encoder(ck)
    ds = dataset()
    y = load(ref / "labels.pt")[45000:]
    assert torch.equal(y, frozen["y"])
    signal, meta, ii = load(base / "val.pt", "cpu")
    assert list(ds.indices) == ii
    mask = meta["patch"].cuda()
    weak = ((meta["width"] <= 2) & (meta["band"] == 0)).cuda()
    x = torch.stack([ds.dataset[i][0] for i in ii])
    x = torch.cat((x, x.flip(-1), signal.flatten(0, 1))).cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        starts = [e.start(b) for b in x.split(500)]
        targets = [e.run(h, r, "1234")[0][:, 8:].bfloat16() for h, r in starts[:10]]
    rows = []
    results = {}
    for path in paths:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = [e.run(h, r, path, check=j == 0) for j, (h, r) in enumerate(starts)]
        for key in methods:
            vs = []
            for j in range(10):

                def read(i):
                    value, hist = z[i]
                    return correct(value[:, 8:].bfloat16().float(), hist, path, maps, key)

                v, b, c, d = [read(j + i) for i in (0, 10, 20, 30)]
                a = z[j][0].bfloat16().float()
                if path == "1234":
                    assert torch.equal(v, a[:, 8:])

                cls = a[:, 0]
                mean = v.mean(1)
                pooled_z = (cls + a[:, 8:].mean(1)) / 2
                if "-" in path or len(path) <= 2:
                    pooled_z = pooled_z @ pooled["proj"] + pooled["bias"]
                predicts = ((pooled_z - frozen["u"][-1]) @ frozen["w"][-1]).argmax(-1)
                pred = ((torch.stack((cls, mean)) - probes["u"]) @ probes["w"]).argmax(-1)
                flip = spatial(v, b)
                cos = F.cosine_similarity(v, targets[j].float(), dim=-1).mean(-1)

                def score(t):
                    return (t @ probes["dw"] + probes["db"]).squeeze(-1)

                neg = score(c).amax(-1)
                pos, which = score(d).max(-1)
                hits = mask[j * 500 : (j + 1) * 500].gather(1, which[:, None]).squeeze(1)
                labels = y[j * 500 : (j + 1) * 500]
                vs.append(
                    torch.stack([predicts == labels, pred[0] == labels, pred[1] == labels, *flip, cos, hits, pos, neg])
                )
            vals = torch.cat(vs, 1)
            assert vals.isfinite().all()
            results[path, key] = vals.cpu()

            def pct(t):
                return round(t.double().mean().item() * 100, 5)

            rows.append(
                dict(
                    arm=arm,
                    path=path,
                    method=key,
                    pooled=pct(vals[0]),
                    cls=pct(vals[1]),
                    visual=pct(vals[2]),
                    mirror=pct(vals[3]),
                    margin=vals[4].mean().item(),
                    cosine=vals[5].mean().item(),
                    local=pct(vals[6]),
                    weak=pct(vals[6, weak]),
                    auroc=auc(vals[7], vals[8]),
                )
            )
            if path in frozen["preds"] and key == "raw" and "-" not in path and len(path) >= 3:
                assert abs(rows[-1]["pooled"] - pct(frozen["preds"][path] == y)) <= 0.05
        print(path, rows[-1]["visual"])
    with (dest / f"{arm}-cifar.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    torch.save(results, dest / f"{arm}-outcomes.pt")


if __name__ == "__main__":
    main()
