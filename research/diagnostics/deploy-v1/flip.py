"""Score independently routed mirrored views, holding image order constant."""

import json

import torch
from common import load, root
from policy import adapt, score
from probe import gates, spatial


heads, scale = load(root / "weights.pt")
params, t, cuts = load(root / "heads.pt")
ev = load(root / "evidence.pt")
m = {k: [] for k in cuts}
for i in range(90, 100):
    a = load(root / f"cache-{i:02}.pt").float()
    b = load(root / f"flip-{i}.pt").float()
    si = torch.stack([score("I", x, None, None, q, scale)[0] for x, q in zip(b, heads)])
    ss = -(((b[:3, :, 0] - params[0][0][:3]) @ params[0][1][:3]) * t[:3, None, None]).softmax(-1).amax(-1)
    y, z = [torch.stack([adapt(h, q)[:, 1:] for h, q in zip(v, heads + [None])]) for v in (a, b)]
    idx = torch.arange(500, device="cuda")
    for key, cut in cuts.items():
        f = gates(si if key[0] == "I" else ss, cut)
        c = ev[key][0][500 * (i - 90) : 500 * (i - 89)]
        ra, ga = spatial(a[c, idx, 1:], b[f, idx, 1:])
        rb, gb = spatial(y[c, idx], z[f, idx])
        m[key].append(torch.stack([ra, ga, rb, gb, (c != f).float()]))
(root / "flip.json").write_text(json.dumps({k: torch.cat(v, 1).mean(1).tolist() for k, v in m.items()}, indent=2))
