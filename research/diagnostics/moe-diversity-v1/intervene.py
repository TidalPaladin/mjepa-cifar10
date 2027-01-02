"""Counterfactual replay. Keep the original final-exit probes and the entire recurrent core fixed."""

import csv
import itertools
import sys
from collections import defaultdict

import torch
import torch.nn.functional as F
from cache import dest, finish, load, setup
from probe import spatial


def variants(d, b, chunk, extra):
    a = d["a"].float()
    out = d["outs"]

    def mix(mask, bank=out):
        weights = mask / mask.sum(-1, keepdim=True).clamp_min(1)
        return sum(bank[j].float() * weights[..., j, None] for j in range(4)).bfloat16()

    yield "native", d["actual"].clone()
    if extra:
        for perm in itertools.permutations(range(4)):
            if all(i != j for i, j in enumerate(perm)):
                yield "relabel_" + "".join(map(str, perm)), mix(a, [out[j] for j in perm])

        def average(t, layers):
            return F.linear(
                t, torch.stack([j.weight for j in layers]).mean(0), torch.stack([j.bias for j in layers]).mean(0)
            )

        u, g = average(d["z"], b.up).chunk(2, -1)
        yield "dense_merged", average(u * F.silu(g), b.down)
        return
    yield "reconstructed", mix(a)
    yield "bypass", torch.zeros_like(d["actual"])
    yield "all_mean", out.float().mean(0).bfloat16()
    n = len(a) // 2
    mirror = torch.cat([torch.arange(8), 8 + torch.arange(64).view(8, 8).flip(1).flatten()]).cuda()
    for seed in range(5):
        g = torch.Generator(device="cuda").manual_seed(1000 * seed + chunk + 17)
        for name in ("shuffle_visual", "balanced"):
            start = 8 if name == "shuffle_visual" else 0
            order = torch.rand(n, 72 - start, generator=g, device="cuda").argsort(1) + start
            if start:
                order = torch.cat([torch.arange(8, device="cuda").expand(n, 8), order], 1)
                both = torch.cat([order, mirror[order[:, mirror]]])
                rand = a.gather(1, both[..., None].expand_as(a))
                assert torch.equal(rand.sum(1), a.sum(1))
            else:
                rand = F.one_hot(order % 4, 4).float()
                rand = torch.cat([rand, rand[:, mirror]])
            yield f"{name}_{seed}", mix(rand)
    for j in range(4):
        other = a.clone()
        other[..., j] = 0
        yield f"drop_{j}", mix(other)
        for sl, name in [(slice(0, 8), "global"), (slice(8, None), "patch")]:
            mask = a.clone()
            mask[:, sl, j] = 0
            yield f"drop_{name}_{j}", mix(mask)
        yield f"only_{j}", out[j].clone()
        for k in range(4):
            if k == j:
                continue
            alt = a.clone()
            alt[..., k] += alt[..., j]
            alt[..., j] = 0
            yield f"sub_{j}_{k}", mix(alt)
    for pair in [*itertools.combinations(range(4), 2), tuple(range(4))]:

        def project(t, layers):
            return F.linear(
                t,
                torch.stack([layers[j].weight for j in pair]).mean(0),
                torch.stack([layers[j].bias for j in pair]).mean(0),
            )

        h, g = project(d["z"], b.up).chunk(2, -1)
        merged = project(h * F.silu(g), b.down)
        yield "merge_" + "".join(map(str, pair)), mix(a, [merged if j in pair else out[j] for j in range(4)])


@torch.no_grad()
def main(arm, extra=False):
    m, old = setup(arm)
    block = m.get_block(3)
    data = defaultdict(list)
    ids = [3, 7, 11]
    u, w, y = old["u"][ids], old["w"][ids], old["y"]
    for chunk in range(20):
        d = load(dest / arm / f"{chunk}.pt")
        with torch.autocast("cuda", torch.bfloat16):
            if chunk == 0:
                _, _, r = m._prepare_encoder(torch.cat([d["x"], d["x"].flip(-1)]))
            for name, update in variants(d, block.mlp, chunk, extra):
                z = finish(m, d["before"] + block.layer_scale_mlp(update), r)
                with torch.autocast("cuda", enabled=False):
                    v = z[:250, 1:].float().mean(1)
                    c = z[:250, 0].float()
                    pred = ((torch.stack([(v + c) * 0.5, v, c]) - u) @ w).argmax(-1)
                    sp = spatial(z[:250, 1:], z[250:, 1:])
                    data[name].append(torch.cat([pred.float(), sp]))
        print(chunk, arm, len(data), flush=True)
    full = {k: torch.cat(v, 1).cpu() for k, v in data.items()}
    if extra:
        arm += "-extra"
    torch.save(full, dest / f"{arm}-per-image.pt")
    ref = full["native"]
    print(
        "native prediction match", (ref[:3] == old["predictions"]["False"][ids].cpu()).float().mean().item(), flush=True
    )
    assert torch.equal(ref[:3], old["predictions"]["False"][ids].cpu())
    y = y.cpu()
    with (dest / f"{arm}-scores.csv").open("w") as f:
        wr = csv.writer(f, lineterminator="\n")
        wr.writerow(["condition", "combined", "visual", "cls", "mirror", "margin", "flips", "delta", "lo", "hi"])
        idx = torch.randint(len(y), (2000, len(y)), generator=torch.Generator().manual_seed(137))
        for k, t in full.items():
            delta = ((t[0] == y).float() - (ref[0] == y).float()) * 100
            ci = delta[idx].mean(1).quantile(torch.tensor([0.025, 0.975]))
            wr.writerow(
                [
                    k,
                    *[
                        round(v, 5)
                        for v in [
                            *((t[:3] == y).float().mean(1) * 100).tolist(),
                            100 * t[3].mean().item(),
                            t[4].mean().item(),
                            100 * (t[0] != ref[0]).float().mean().item(),
                            delta.mean().item(),
                            *ci.tolist(),
                        ]
                    ],
                ]
            )


if __name__ == "__main__":
    main(sys.argv[2], len(sys.argv) > 3)
