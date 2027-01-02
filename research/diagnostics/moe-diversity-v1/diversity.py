"""Characterize frozen prefix banks on common inputs and natural assignments."""

import csv
import itertools
import sys

import torch
from cache import dest, load, setup
from torch.nn.functional import cosine_similarity

from mjepa_cifar10.data import MEAN, STD


def write(arm, key, rows):
    with (dest / f"{arm}-{key}.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def attributes(x):
    rgb = x * x.new_tensor(STD)[None, :, None, None] + x.new_tensor(MEAN)[None, :, None, None]
    patches = rgb.unfold(2, 4, 4).unfold(3, 4, 4).flatten(2, 3)
    luma = (patches * x.new_tensor([0.299, 0.587, 0.114])[None, :, None, None, None]).sum(1)
    dx = luma.diff(dim=-1).abs().mean((-2, -1))
    dy = luma.diff(dim=-2).abs().mean((-2, -1))
    chroma = (patches.amax(1) - patches.amin(1)).mean((-2, -1))
    return torch.stack(
        [luma.mean((-2, -1)), luma.std((-2, -1)), (dx + dy) / 2, dx - dy, chroma, *patches.mean((-2, -1)).unbind(1)], -1
    )


def cos(x, y):
    return cosine_similarity(x, y, dim=-1).mean().item()


@torch.no_grad()
def main(arm):
    m, old = setup(arm)
    b = m.get_block(3).mlp
    samples = []
    routes = []
    attrs = []
    errors = []
    for chunk in range(20):
        d = load(dest / arm / f"{chunk}.pt")
        a = d["a"][:250].float()
        y = d["outs"][:, :250]
        samples.append(y.contiguous())
        routes.append(a)
        attrs.append(attributes(d["x"]))
        ref = d["actual"][:250].float()
        pred = (y.float() * a.permute(2, 0, 1)[..., None]).sum(0) / a.sum(2, keepdim=True).clamp_min(1)
        errors.append(((pred - ref).norm() / ref.norm()).item())
    print(arm, "max relative reconstruction error", max(errors), flush=True)
    ys = torch.cat(samples, 1)
    a = torch.cat(routes)
    x = torch.cat(attrs)
    weights = []
    pairs = list(itertools.combinations(range(4), 2))
    for i, j in pairs:
        r = dict(pair=f"{i}-{j}")
        for k, p in [
            ("router", b.router.weight),
            ("value", [u.weight.chunk(2)[0] for u in b.up]),
            ("gate", [u.weight.chunk(2)[1] for u in b.up]),
            ("down", [v.weight for v in b.down]),
        ]:
            r[k] = cos(p[i].flatten(), p[j].flatten())
        weights.append(r)
    write(arm, "weights", weights)
    sims = []
    usage = []
    for region, sl in [("cls", slice(0, 1)), ("register", slice(1, 8)), ("patch", slice(8, None))]:
        v = ys[:, :, sl].flatten(1, 2).float()
        active = a[:, sl].flatten(0, 1).bool()
        center = v - v.mean(1, keepdim=True)
        norms = [(t.T @ t).norm() for t in center]
        for i, j in pairs:
            cka = (center[i].T @ center[j]).square().sum() / (norms[i] * norms[j])
            sims.append(
                dict(
                    region=region,
                    pair=f"{i}-{j}",
                    cosine=cos(v[i], v[j]),
                    centered_cosine=cos(center[i], center[j]),
                    cka=cka.item(),
                    co_selected=(active[:, i] & active[:, j]).float().mean().item(),
                )
            )
        for i in range(4):
            n = v[i].norm(dim=-1)

            def mean(sel):
                return n[sel].mean().item() if sel.any() else ""

            usage.append(
                dict(
                    region=region,
                    expert=i,
                    selected=active[:, i].float().mean().item(),
                    output_norm=n.mean().item(),
                    when_chosen=mean(active[:, i]),
                    when_skipped=mean(~active[:, i]),
                )
            )
    write(arm, "function", sims)
    write(arm, "usage", usage)
    patch = a[:, 8:]
    labels = old["y"]
    features = ["brightness", "contrast", "edge", "dx_minus_dy", "chroma", "red", "green", "blue"]
    rows = []
    classes = []
    for i in range(4):
        sel = patch[:, :, i]
        rates = torch.stack([sel[labels == j].mean() for j in range(10)])
        classes.append(
            dict(
                expert=i,
                **dict(
                    zip(
                        ["plane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"],
                        rates.tolist(),
                        strict=True,
                    )
                ),
                position_min=sel.mean(0).min().item(),
                position_max=sel.mean(0).max().item(),
            )
        )
        for kind, dims in [("raw", ()), ("within_image", (1,)), ("within_position", (0,))]:

            def center(t):
                return t - t.mean(dims, keepdim=True) if dims else t

            f = center(x).flatten(0, 1)
            s = center(sel).flatten()
            rows.append(
                dict(
                    expert=i,
                    correction=kind,
                    **dict(
                        zip(
                            features,
                            cosine_similarity(f - f.mean(0), (s - s.mean())[:, None], dim=0).tolist(),
                            strict=True,
                        )
                    ),
                )
            )
    write(arm, "properties", rows)
    write(arm, "classes", classes)
    print(arm, "done", flush=True)


if __name__ == "__main__":
    main(sys.argv[2])
