"""Score previously locked readouts and paired decisions, including independent flip routes."""

import csv
import json
import statistics

import torch
from readout import read, root
from run import load
from torch.nn import functional as F


def get(file):
    return torch.load(root / file, weights_only=True, map_location="cuda")


@torch.inference_mode()
def main():
    mods, args = load()
    heads = get("probes.pt")
    y = get("validation-targets.pt")
    x, f = get("val0.pt"), get("val1.pt")
    counts = get("counts.pt")
    times = json.loads((root / "times.json").read_text())
    idx = torch.arange(len(y), device="cuda")
    mirror = torch.arange(64, device="cuda").view(8, 8).flip(1).flatten()

    def correct(z, k):
        mu, w = heads[k]
        return (((z - mu).double() @ w).argmax(1) == y).float() * 100

    outputs = {}
    for kind in "RLCPD":

        def adapted(data):
            return torch.stack([read(z, i, kind, mods, args[0]) for i, z in enumerate(data)])

        a, b = adapted(x), adapted(f)
        cls = torch.stack(
            [correct(z[:, 0], ("R" if i == 3 else kind.replace("D", "P")) + str(i)) for i, z in enumerate(a)]
        )
        fixed = torch.stack([correct(z[:, 0], "cls") for z in a])
        visual = torch.stack([correct(z[:, 1:].mean(1), "visual") for z in a])
        err = torch.stack([1 - F.cosine_similarity(z[:, 0], x[3, :, 0]) for z in a])
        for key in ["F1", "F2", "F3", "F4", *[k for k in counts if k != "A" and not k.endswith("flip")]]:
            if key[0] == "F":
                c = fc = torch.full_like(idx, int(key[-1]) - 1)
                if key == "F4" and kind != "R":
                    continue
            else:
                c, fc = counts[key] - 1, counts[key + "flip"] - 1
            u = F.normalize(a[c, idx, 1:], dim=-1)
            v = F.normalize(b[fc, idx, 1:], dim=-1)
            flip = ((u @ v.transpose(1, 2)).argmax(-1) == mirror).float().mean(1) * 100
            gap = (u * (v[:, mirror] - v.roll(1, 0)[:, mirror])).sum(-1).mean(1)
            outputs[key + "-" + kind] = {
                k: t.cpu()
                for k, t in dict(
                    probe=cls[c, idx],
                    transfer=fixed[c, idx],
                    visual=visual[c, idx],
                    flip=flip,
                    gap=gap,
                    cls_error=err[c, idx],
                    loops=c + 1,
                ).items()
            }
            del u, v
        del a, b
    torch.save(outputs, root / "paired.pt")
    rows = []
    for tag, values in outputs.items():
        key, kind = tag.split("-")
        row = {"policy": key, "readout": kind}
        for k, v in values.items():
            t = v.double()
            assert torch.isfinite(t).all()
            row[k] = round(t.mean().item(), 6)
            if k in ("probe", "transfer", "visual", "flip") and key != "F4":
                ref = outputs[key + ("-R" if key[0] == "F" else "-L")][k].double()
                delta = t - ref
                row[k + "_diff"] = round(delta.mean().item(), 4)
                row[k + "_margin95"] = round(1.96 * delta.std().item() / len(t) ** 0.5, 4)
        samples = times.get("A" if key == "F4" else tag)
        if samples:
            row["us"] = round(statistics.median(samples), 2)
            row["saving_pct"] = round(100 * (1 - statistics.median(samples) / statistics.median(times["A"])), 2)
        rows.append(row)
        if key in ["F1", "F2", "F4", "I2.29", "S2.29"]:
            print(tag, *[row[k] for k in ("probe", "transfer", "visual", "flip")], row.get("us", ""))
    with (root / "results.csv").open("w") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
