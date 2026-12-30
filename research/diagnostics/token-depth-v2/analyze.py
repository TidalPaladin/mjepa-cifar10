"""Paired evaluation by held-out image, including routing at injection sites."""

import csv
import json
from pathlib import Path

import torch
from common import base, load
from schedule import batches, cases, dest
from schedule import budget as counts


def write(filename, rows):
    with (dest / filename).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read(p):
    return load(p, "cpu")


_, info, _ = read(base / "val.pt")
weak = (info["width"] <= 2) & (info["band"] == 0)
strong = (info["width"] >= 4) & (info["band"] == 2)
patch = info["patch"].float()
rows = []
retention = []
pairs = []
series = {}
groups = []
uniform = {f"uniform{i}": (64,) * (i - 1) for i in range(1, 5)}
consistency = []
baseline = Path("/mnt/data/compass-gram-v1/J")
for root, opts in [
    (baseline, uniform),
    *((dest / f"group-{j}", {c: counts(c, 64) for c in batch}) for j, batch in enumerate(batches)),
]:
    if not (root / "summary.json").exists():
        continue
    z = read(root / "frozen.pt")
    assert z["sha"] == json.loads((baseline / "summary.json").read_text())["sha"]
    effects = read(root / "effects.pt")
    sig = list(csv.DictReader((root / "signals.csv").open()))
    for i, (case, budget) in enumerate(opts.items()):
        if case in series:
            assert torch.equal(series[case]["combined"], z["correct"][2, i])
            continue
        key = f"F{i + 1}"
        hit, loc, p, b, t = effects["H0", key]
        cls, vis, comb = z["correct"][:, i]
        metrics = dict(
            cls=cls,
            visual=vis,
            combined=comb,
            mirror=z["flip"][i, 0],
            response=z["response"][i],
            loc=loc,
            weak_loc=loc[weak],
            sens=hit,
            spec=b <= t,
        )
        series[case] = metrics
        for v in sig:
            if v["head"] == "H0" and v["route"] == key:
                groups.append(dict(case=case, **{k: a for k, a in v.items() if k not in ("head", "route", "loops")}))
                if v["group"] == "all":
                    auc = float(v["auroc"])
        qkv = 3 * 384**2
        other = 384**2 + 3 * 384 * 3584 + 2 * 72 * 384
        dense = 72 * (qkv + other)
        core = 1 + sum((72 * qkv + (8 + k) * other) / dense for k in budget)
        rows.append(
            dict(
                case=case,
                counts="-".join(map(str, (64, *budget))),
                patch_loops=1 + sum(budget) / 64,
                core_equivalent=core,
                encoder_pct=100 * (4 + 2 * core) / 12,
                **{k: v.double().mean().item() * 100 for k, v in metrics.items()},
                auroc=auc,
            )
        )
        if root != Path("/mnt/data/compass-gram-v1/J"):
            mask = read(root / "history.pt")[i, : len(budget)]
            flip = read(root / "flip_masks.pt")[i, : len(budget)]
            a = flip[:, ::2].flatten(1, 2)
            bflip = flip[:, 1::2].flatten(1, 2).reshape(len(budget), 5000, 8, 8).flip(-1).flatten(-2)
            assert all((v.sum(-1) == k).all() for v, k in zip(a, budget, strict=True))
            for j, k in enumerate(budget):
                same = (a[j] & bflip[j]).float().sum(-1).mean().item() / k
                consistency.append(
                    dict(case=case, visit=j + 2, retained=k, mirror_overlap_pct=same * 100, chance_pct=100 * k / 64)
                )
            assert all((a.sum(-1) == k).all() for a, k in zip(mask, budget, strict=True))
            assert not (mask[1:] & ~mask[:-1]).any()
            for j, (clean, pos) in enumerate(zip(*mask.chunk(2, dim=1))):
                for group, idx in [("all", torch.ones_like(weak)), ("weak", weak), ("strong", strong)]:

                    def frac(a):
                        return ((patch * a).sum(-1) / patch.sum(-1))[idx].mean().item() * 100

                    retention.append(
                        dict(
                            case=case,
                            visit=j + 2,
                            group=group,
                            uniform_pct=budget[j] / 64 * 100,
                            clean_site_pct=frac(clean),
                            signal_site_pct=frac(pos),
                        )
                    )
write("consistency.csv", consistency)
for case in cases:
    if case not in series:
        continue
    refs = list(uniform)
    if case.startswith("L"):
        refs.append("R" + case[1:])
    if case in ("Lfront", "Llinear", "Lpersistent"):
        refs.append("Ld4r500")
    for ref in refs:
        for k, v in series[case].items():
            delta = (v.double() - series[ref][k].double()) * 100
            m = delta.mean().item()
            ci = 1.96 * delta.std().item() / len(delta) ** 0.5
            pairs.append(dict(case=case, reference=ref, metric=k, delta=m, lo=m - ci, hi=m + ci))
write("results.csv", rows)
write("paired.csv", pairs)
write("retention.csv", retention)
write("strata.csv", groups)
for row in rows:
    print(
        row["case"],
        *[round(row[k], 2) for k in ("core_equivalent", "combined", "visual", "mirror", "loc", "weak_loc", "auroc")],
    )
