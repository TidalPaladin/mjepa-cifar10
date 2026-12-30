import torch
import torch.nn.functional as F
from common import base, load, root
from heads import Adapter, prepare, train
from policy import score
from probe import gates, threshold


def get(split, n):
    x = torch.empty(4, 2 * n, 65, 384, device="cuda", dtype=torch.bfloat16)
    for j in range(2 * n // 500):
        x[:, 500 * j : 500 * (j + 1)] = load(root / f"{split}-{j}.pt")
    return x


def predict(net, x):
    return torch.cat([net(b.float().flatten(1, -2)).view(len(b), b.shape[1], -1) for b in x.split(250, 1)], 1)


def route(z, heads, scale, params, t):
    out = []
    for b in z.split(250, 1):
        s = torch.stack([score("I", x.float(), None, None, q, scale)[0] for x, q in zip(b, heads)])
        sup = -(((b[:3, :, 0].float() - params[0][0][:3]) @ params[0][1][:3]) * t[:3, None, None]).softmax(-1).amax(-1)
        out.append(torch.stack([s, sup]))
    return torch.cat(out, -1)


def main():
    torch.set_float32_matmul_precision("high")
    info = {}
    signals = {}
    raw = {}
    for key, n in [("fit", 10000), ("cal", 2500), ("val", 5000)]:
        x, meta, ii = load(base / f"{key}.pt", "cpu")
        info[key] = meta
        assert len(ii) == n
        masks = meta["patch"].float().cuda()
        signals[key] = torch.cat([torch.zeros_like(masks), masks])
        raw[key] = F.pixel_unshuffle(x.flatten(0, 1), 4).flatten(2).transpose(1, 2).contiguous().cuda().unsqueeze(0)
    z = get("fit", 10000)
    cal = get("cal", 2500)
    val = get("val", 5000)
    heads, scale = load(root / "weights.pt")
    params, t, cuts = load(root / "heads.pt")
    torch.set_float32_matmul_precision("highest")
    gate = {}
    for sp, v in [("cal", cal), ("val", val)]:
        ic, sc = route(v, heads, scale, params, t)
        gate[sp] = dict(I=gates(ic, cuts["I2.29"]), S=gates(sc, cuts["S2.29"]))
    torch.set_float32_matmul_precision("high")
    preds = {}

    def save(k, net, x, y):
        preds[k] = [predict(net, v).cpu() for v in [x, y]]
        torch.save(net.state_dict(), root / f"signal-{k}.pt")
        print(k, flush=True)

    sample = load(root / "patchsample.pt").float()
    for h in range(6):
        torch.manual_seed(17)
        a = prepare(sample, h)
        net = train(z[:, :, 1:], signals["fit"], h, a, epochs=12, bs=256)
        save(f"H{h}", net, cal[:, :, 1:], val[:, :, 1:])
    for key in ["fit", "cal", "val"]:
        x = raw[key]
        gray = x.view(1, x.size(1), 64, 3, 16).mean(-2)
        centered = gray - gray.mean(-1, keepdim=True)
        raw[key] = torch.cat([x, centered.abs(), centered.square()], -1)
    net = train(raw["fit"], signals["fit"], 1, Adapter(0), epochs=12, bs=256)
    save("raw", net, raw["cal"], raw["val"])
    for k in ("cls", "mean", "avg"):

        def globalx(v):
            if k == "cls":
                return v[:, :, :1]
            if k == "mean":
                return v[:, :, 1:].mean(2, keepdim=True)
            return (v[:, :, :1] + v[:, :, 1:].mean(2, keepdim=True)) * 0.5

        net = train(globalx(z), signals["fit"].amax(-1, keepdim=True), 0, Adapter(0), epochs=12, bs=256)
        save(k, net, globalx(cal), globalx(val))
    # Confidence of the per-exit dense detector, calibrated for exits using only the paired calibration data.
    for sp, v in zip(("cal", "val"), preds["H0"]):
        if sp == "cal":
            u = v.amax(-1)
            neg = u[:, :2500]
            bias = neg.quantile(0.95, dim=1, keepdim=True)
            std = neg.std(1, keepdim=True).clamp_min(1e-6)
        score0 = -((v.amax(-1) - bias) / std).abs()[:3]
        if sp == "cal":
            cut = threshold(score0.cuda(), 2.29)
        gate[sp]["task"] = gates(score0, cut)
    torch.save((preds, gate), root / "signal.pt")


if __name__ == "__main__":
    main()
