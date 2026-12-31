"""Exercise the combined inference path and check against saved paired outputs."""

import json

import torch
from common import dataset, load
from core import Encoder, arm, ck, correct, old, paths, root
from policy import read, use_map
from torch.nn import functional as F


@torch.no_grad()
def main():
    ds = dataset()
    x = torch.stack([ds.dataset[i][0] for i in ds.indices[:500]]).cuda()
    e = Encoder(ck)
    maps = load(root / f"{arm}-maps.pt")["maps"]
    pooled = load(old / f"{arm}-unlabeled.pt")
    outcomes = load(root / f"{arm}-outcomes.pt")
    probe = load(root / f"{arm}-probes.pt")
    ref = load(old / f"{arm}.pt")
    y = ref["y"][:500]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h, r = e.start(x)
    rows = []
    for path in paths:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = e.run(h, r, path)[0]
        a = z.bfloat16().float()
        for key in ["r32", "r64"]:
            op = maps[key][1]
            p, v = read(a, op, pooled, path)
            expected = correct(a, maps, key, path)[:, 8:] if use_map(path) else a[:, 8:]
            torch.testing.assert_close(v, expected, rtol=0, atol=0)

            def pred(t, b, w):
                return ((t - b) @ w).argmax(-1)

            gp = pred(p, ref["u"][-1], ref["w"][-1])
            vp = pred(v.mean(1), probe["u"][1], probe["w"][1])
            assert torch.equal(gp == y, outcomes[path, "pooled" if use_map(path) else "raw"][0, :500].bool())
            assert torch.equal(vp == y, outcomes[path, key if use_map(path) else "raw"][2, :500].bool())
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pb, vb = read(z, op, pooled, path)
            rows.append(
                dict(
                    path=path,
                    key=key,
                    visual_cos=F.cosine_similarity(v, vb.float(), dim=-1).mean().item(),
                    pool_cos=F.cosine_similarity(p, pb.float(), dim=-1).mean().item(),
                )
            )
    stats = {k: min(r[k] for r in rows) for k in ("visual_cos", "pool_cos")}
    print(arm, len(rows), stats)
    assert min(stats.values()) > 0.999
    (root / f"{arm}-checks.json").write_text(json.dumps(rows, indent=2) + "\n")


main()
