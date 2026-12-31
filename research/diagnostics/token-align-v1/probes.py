"""Evaluation-only fixed full-depth visual, CLS, and local signal heads."""

import torch
from common import base, dataset, ids, load
from common import root as ref
from core import Encoder, arm, ck, root, sha
from heads import Adapter, train
from probe import fit


def main():
    assert load(root / f"{arm}-maps.pt")["sha"] == sha
    e = Encoder(ck)
    ds = dataset()
    xlist = []

    @torch.no_grad()
    def full(x):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return e.run(*e.start(x), "1234")[0].bfloat16()

    for i in range(0, 40000, 500):
        x = torch.stack([ds.dataset[t][0] for t in ids[i : i + 500]]).cuda()
        z = full(x).float()
        xlist.append(torch.stack([z[:, 0], z[:, 8:].mean(1)]))
    y = load(ref / "labels.pt")
    u, w = fit(torch.cat(xlist, 1), y[:40000])
    print("class heads", u.shape)
    x, meta, idx = load(base / "fit.pt", "cpu")
    assert not set(idx) & set(ds.indices)
    x = x.flatten(0, 1)
    signals = torch.cat([torch.zeros_like(meta["patch"]), meta["patch"]]).float().cuda()
    # Same full-depth detector schedule as H0. One output stream.
    f = torch.empty(len(x), 64, 384, device="cuda", dtype=torch.bfloat16)
    for i, b in enumerate(x.split(500)):
        f[i * 500 : i * 500 + len(b)] = full(b.cuda())[:, 8:]
    torch.set_float32_matmul_precision("high")
    net = train(f[None], signals, 1, Adapter(0), epochs=12, bs=256)
    torch.save(dict(u=u, w=w, dw=net.w[0], db=net.b[0], sha=sha), root / f"{arm}-probes.pt")
    print("probes saved", arm)


if __name__ == "__main__":
    main()
