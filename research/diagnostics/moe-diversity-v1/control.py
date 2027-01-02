"""Bypass one physical MLP and measure its scaled update relative to its input."""

import csv
import sys
from contextlib import ExitStack

import torch
from cache import dest, load, setup
from common import images
from probe import spatial


@torch.no_grad()
def main(arm):
    if arm == "j":
        from common import model

        m = model()
        old = load("/mnt/data/moe-placement-v1/j.pt")
    else:
        m, old = setup(arm)
    xs = images()
    y = old["y"]
    u, w = old["u"][:4], old["w"][:4]
    rows = []
    for test in [-1, 0, 1, 2, 3, 4, 5]:
        results = []
        for x in xs.split(250):
            stats = []
            state = []

            def enter(mod, args):
                state.append(args[0])

            def disable(mod, args, out):
                t = state.pop()
                stats.append(
                    torch.stack(
                        [
                            out[:250, s].float().flatten(1).norm(dim=1) / t[:250, s].float().flatten(1).norm(dim=1)
                            for s in (slice(0, 8), slice(8, None))
                        ]
                    )
                )
                return torch.zeros_like(out)

            with ExitStack() as stack, torch.autocast("cuda", torch.bfloat16):
                if test >= 0:
                    b = m.get_block(test)
                    stack.enter_context(b.mlp.register_forward_pre_hook(enter))
                    stack.enter_context(b.layer_scale_mlp.register_forward_hook(disable))
                exits = m.forward_iterations(torch.cat([x, x.flip(-1)]))
            z = torch.stack([e.visual_tokens.bfloat16() for e in exits])
            v = z[:, :250].float().mean(2)
            c = torch.stack([e.dense_features[:250, 0].bfloat16().float() for e in exits])
            pred = (((v + c) * 0.5 - u) @ w).argmax(-1)
            sp = spatial(z[-1, :250], z[-1, 250:])
            results.append(torch.cat([pred, sp, *stats]))
        t = torch.cat(results, 1)
        if test == -1:
            ref = t[:4]
            assert torch.equal(ref, old["preds"][:4] if arm == "j" else old["predictions"]["False"][:4])
        else:
            assert t.shape[0] == (8 if test < 4 else 14)
        delta = ((t[3] == y).float() - (ref[3] == y).float()) * 100
        row = dict(
            block=test + 1,
            **{f"exit{i + 1}": round(100 * v.item(), 3) for i, v in enumerate((t[:4] == y).float().mean(1))},
            delta=delta.mean().item(),
            mirror=t[4].mean().item() * 100,
            flips=100 * (t[3] != ref[3]).float().mean().item(),
        )
        if test >= 0:
            row.update(global_ratio=t[6].mean().item(), patch_ratio=t[7].mean().item())
        rows.append(row)
        print(arm, row, flush=True)
        if test == 3 and arm != "j":
            replay = load(dest / f"{arm}-per-image.pt")["bypass"]
            assert torch.equal(replay[0], t[3])
    with (dest / f"{arm}-control.csv").open("w") as f:
        wr = csv.DictWriter(f, fieldnames=rows[-1], lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)


for arm in sys.argv[2:]:
    main(arm)
