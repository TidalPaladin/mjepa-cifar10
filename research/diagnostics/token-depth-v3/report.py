"""Apply one fixed readout and two label-free feature alignment baselines."""

import csv
from pathlib import Path

import torch
from schedule import anchors, budget, cases, dest
from torch.nn import functional as F


def load(p):
    return torch.load(p, weights_only=True, map_location="cpu")


def write(file, rows):
    with (dest / file).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def align(x, y):
    # Regress the residual toward the reference. The identity prior protects the native path.
    u = x.mean(0, keepdim=True)
    v = (y - x).mean(0, keepdim=True)
    a = x - u
    c = a.T @ a
    w = torch.linalg.solve(c + 0.01 * c.diagonal().mean() * torch.eye(c.size(0)), a.T @ (y - x - v))
    return torch.eye(c.size(0)) + w, v - u @ w


def pct(a):
    return a.double().mean().item() * 100


def readout(z, f):
    return (z - f[0][3]) @ f[1][3]


def auc(a, b):
    b = b.sort().values
    return (torch.searchsorted(b, a) + torch.searchsorted(b, a, right=True)).double().mean().item() * 50 / len(b)


ref = load(Path("/mnt/data/compass-gram-v1/J/frozen.pt"))
params = ref["params"]


def batch(k):
    return load(dest / f"{k}.pt")


base = batch("1234")["z"][2]
cal = base[:5000]
# Each of the 5,000 independent calibration images contributes one source budget and one target.
mix = cal.clone()
for i, k in enumerate(anchors):
    mix[i::3] = batch(k)["z"][2, i:5000:3]
shared = align(mix, cal)
torch.save(shared, dest / "shared.pt")
targets = load("/mnt/data/deploy-v1/J/labels.pt")[45000:]
_, info, _ = load("/mnt/data/deploy-v1/val.pt")
mask = info["patch"]
weak = (info["width"] <= 2) & (info["band"] == 0)
mixtures = load(dest / "mixtures.pt")
results = []
intervals = []
predictions = {}
ref_logits = readout(base[5000:], params[2])
ref_hits = ref_logits.argmax(1) == targets
assert abs(pct(ref_hits) - pct(ref["correct"][2, 3])) < 0.2
for case in cases:
    if not (dest / f"aligned-{case}.pt").exists():
        continue
    aligned = batch("aligned-" + case)
    b = batch(case)
    z = b["z"]
    x = z[2, 5000:]
    own = align(z[2, :5000], cal)
    logits = {name: readout(v[5000:], p) for name, v, p in zip(("cls", "visual", "fixed"), z, params, strict=True)}
    for name, (w, bias) in [("shared", shared), ("specific", own)]:
        logits[name] = readout(x @ w + bias, params[2])
    for name, (u, w) in mixtures.items():
        logits[name] = (x - u) @ w
    logits["aligned"] = readout(aligned["z"][2], params[2])
    logits["aligned_visual"] = readout(aligned["z"][1], params[1])
    pred = {k: v.argmax(1) for k, v in logits.items()}
    predictions[case] = pred
    metrics = {}
    for k, v in pred.items():
        hits = v == targets
        delta = (hits.double() - ref_hits.double()) * 100
        m = delta.mean().item()
        ci = 1.96 * delta.std().item() / len(delta) ** 0.5
        intervals.append(dict(case=case, head=k, delta=m, lower=m - ci, upper=m + ci))
        metrics[k] = pct(hits)
    neg, pos = b["scores"].chunk(2)
    loc = mask[torch.arange(len(pos)), pos.argmax(-1)]
    aneg, apos = aligned["scores"].chunk(2)
    aloc = mask[torch.arange(len(apos)), apos.argmax(-1)]
    metrics.update(
        aligned_local=pct(aloc),
        aligned_weak=pct(aloc[weak]),
        aligned_mirror=pct(aligned["flip"][0]),
        aligned_auroc=auc(apos.amax(1), aneg.amax(1)),
    )
    assert torch.equal(pred["fixed"], pred["native"])
    counts = (64, *budget(case, 64))
    results.append(
        dict(
            case=case,
            visits=len(counts),
            tokens="-".join(map(str, counts)),
            patch_visits=sum(counts) / 64,
            anchor=case in anchors,
            **metrics,
            agreement=pct(pred["fixed"] == ref_logits.argmax(1)),
            cosine=F.cosine_similarity(x, base[5000:]).mean().item(),
            mirror=pct(b["flip"][0]),
            local=pct(loc),
            weak=pct(loc[weak]),
            auroc=auc(pos.amax(1), neg.amax(1)),
        )
    )
write("quality.csv", results)
write("paired.csv", intervals)
torch.save(predictions, dest / "predictions.pt")
print("reference", pct(ref_hits), "count", len(results))
for r in results:
    print(r["case"], *[round(r[k], 2) for k in ["fixed", "shared", "specific", "visual", "mirror", "local"]])
