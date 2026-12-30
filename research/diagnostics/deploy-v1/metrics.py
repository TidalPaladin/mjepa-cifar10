import csv
import json

import torch
from common import base, load, root


def auc(a, b):
    neg = b.sort().values
    return (
        (torch.searchsorted(neg, a.contiguous()).float() + torch.searchsorted(neg, a.contiguous(), right=True).float())
        .mean()
        .item()
        * 50
        / len(neg)
    )


def stats(x):
    return x.float().mean().item() * 100


def main():
    pred, gate = load(root / "signal.pt", "cpu")
    assert pred["raw"][0].shape == (1, 5000, 64)
    pred["cnn"] = load(base / "local.pt", "cpu")[1]
    _, info, ii = load(base / "val.pt", "cpu")
    _, fit, _ = load(base / "fit.pt", "cpu")
    patch = info["patch"]
    n = len(ii)
    idx = torch.arange(n)
    pred["position"] = [fit["patch"].float().mean(0).view(1, 1, 64).expand(1, k, 64) for k in (5000, 10000)]
    # Shuffle positive sources within each class of the matched pairs for a localization null.
    pred["unrelated"] = [torch.cat([half.roll(1, 1) for half in v.chunk(2, 1)], 1) for v in pred["H0"]]
    sub = {
        "all": idx,
        "weak": idx[(info["width"] <= 2) & (info["band"] == 0)],
        "strong": idx[(info["width"] >= 4) & (info["band"] == 2)],
    }
    for f in ["kind", "band", "boundary", "width"]:
        for k in info[f].unique():
            sub[f + str(int(k))] = idx[info[f] == k]
    for k, sel in enumerate(torch.tensor_split(info["texture"].argsort(), 3)):
        sub["texture" + str(k)] = sel
    out = []
    by = {}
    errors = {}
    for key, (cal, val) in pred.items():
        for r in ["F1", "F2", "F3", "F4", "I", "S", "task"]:
            if len(val) == 1 and r != "F1":
                continue

            def select(x, sp):
                c = gate[sp][r] if r in gate[sp] else torch.full((x.size(1),), int(r[-1]) - 1)
                return x[c, torch.arange(len(c))], c

            ca, _ = select(cal, "cal")
            v, c = select(val, "val")
            neg, pos = v.chunk(2)
            low, hi = ca[:2500].amax(-1).quantile(torch.tensor([0.95, 0.99]))
            p = pos.amax(-1)
            b = neg.amax(-1)
            hit = p > low
            loc = patch[idx, pos.argmax(-1)]
            dense = v.size(-1) == 64
            if dense:
                best = pos.argmax(-1)
                u = best % 8
                w = best // 8

                def dist(x, y):
                    return ((u - x // 4) ** 2 + (w - y // 4) ** 2).sqrt()

                a = dist(info["cx"], info["cy"])
                a2 = dist(info["cx2"], info["cy2"])
                distance = torch.where(info["kind"] == 4, torch.minimum(a, a2), a)
                top = pos.topk(2).indices

                def match(x, y):
                    return (top == ((y // 4) * 8 + x // 4)[:, None]).any(1).float()

                multi = info["kind"] == 4
                cover = (match(info["cx"], info["cy"]) + match(info["cx2"], info["cy2"])) / 2
            by[key, r] = (hit, loc, p, b, low)
            for group, sel in sub.items():
                row = dict(
                    head=key,
                    route=r,
                    group=group,
                    n=len(sel),
                    auroc=auc(p[sel], b[sel]),
                    sens95=stats(hit[sel]),
                    spec95=stats(b[sel] <= low),
                    sens99=stats(p[sel] > hi),
                    spec99=stats(b[sel] <= hi),
                    pair=stats(p[sel] > b[sel]),
                    loops=1 + c[n:][sel].float().mean().item(),
                )
                if dense:
                    row.update(
                        local=stats(loc[sel]),
                        detected_local=stats((loc & hit)[sel]),
                        distance=distance[sel].mean().item(),
                        fp_per_image=(neg[sel] > low).sum(1).float().mean().item(),
                    )
                    m = sel[multi[sel]]
                    if len(m):
                        row["multi_recall"] = stats(cover[m])
                if r in gate["val"]:
                    full = by[key, "F4"][0]
                    bad = ~hit & full & (c[n:] < 3)
                    row.update(
                        harm1000=10 * stats(bad[sel]),
                        disagree=stats((hit != full)[sel]),
                        rescued=stats((~hit & full)[sel]),
                    )
                    if group == "all":
                        errors[key + r] = dict(
                            fn_by_exit=c[n:][~hit].bincount(minlength=4).tolist(),
                            positive_counts=c[n:].bincount(minlength=4).tolist(),
                            lost_at_early_exit=c[n:][bad].bincount(minlength=4).tolist(),
                        )
                out.append(row)
    with (root / "signals.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in out for k in row)), lineterminator="\n")
        writer.writeheader()
        writer.writerows(out)
    torch.save(by, root / "effects.pt")
    (root / "errors.json").write_text(json.dumps(errors, indent=2))
    for row in out:
        if row["group"] == "all" and row["head"] == "H0":
            print(row["route"], *[round(row[k], 2) for k in ("auroc", "sens95", "spec95", "local", "loops")])


if __name__ == "__main__":
    main()
