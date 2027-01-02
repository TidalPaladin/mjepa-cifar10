"""Capture the original prefix and evaluate all experts on every held-out token."""

import sys
from pathlib import Path

import torch
from common import dataset, ids, load, root, step
from models import build


def assignment(b, logits, n):
    p = logits.float().softmax(-1)
    if not hasattr(b, "select"):
        return torch.nn.functional.one_hot(p.argmax(-1), 4).bool()
    _, idx = b.select(p)
    mask = torch.zeros(4, n * p.size(1), device=p.device, dtype=torch.bool)
    mask.scatter_(1, idx.view(4, -1), True)
    return mask.T.reshape(n, -1, 4)


dest = Path(__file__).parent


def setup(arm):
    torch.manual_seed(137)
    m = build(arm, True).cuda().eval().requires_grad_(False)
    old = load(Path("/mnt/data/moe-routing-v2") / f"{arm}.pt")
    assert torch.equal(old["y"], load(root / "labels.pt")[45000:])
    return m, old


def finish(m, h, r):
    for i in range(4):
        h, z = step(m, h, r, i)
    return z.bfloat16()


@torch.no_grad()
def main(arm):
    m, old = setup(arm)
    b = m.get_block(3).mlp
    ds = dataset()
    assert len(ds) == 5000 and set(ids).isdisjoint(ds.indices)
    x = torch.stack([a for a, t in ds]).cuda()
    assert torch.equal(torch.tensor([t for a, t in ds]), old["y"].cpu())
    directory = dest / arm
    directory.mkdir(exist_ok=True)

    def hook(mod, args, out):
        cache.append((args[0], out.clone()))

    with torch.autocast("cuda", torch.bfloat16):
        for i, xx in enumerate(x.split(250)):
            cache = []
            both = torch.cat([xx, xx.flip(-1)])
            with b.register_forward_hook(hook):
                result = m(both)
            before, actual = cache[0]
            z = b.base._normalize_input(before, None, None)
            logits = b.router(z)
            a = assignment(b, logits, len(z))
            flat = z.flatten(0, 1)
            counts = torch.full((4,), len(flat), device="cuda", dtype=torch.int32)
            outs = b.expert_outputs(flat.repeat(4, 1), counts, None).view(4, *z.shape)
            combined = (outs.float() * a.permute(2, 0, 1).unsqueeze(-1)).sum(0) / a.sum(-1, keepdim=True).clamp_min(1)
            err = (combined - actual.float()).norm() / actual.float().norm()
            assert err < 0.002, err
            if i == 0:
                _, _, r = m._prepare_encoder(both)
                again = finish(m, before + m.get_block(3).layer_scale_mlp(actual.clone()), r)
                torch.testing.assert_close(again[:, 1:], result.visual_tokens.bfloat16(), rtol=0, atol=0)
                print("replay ok", arm, err.item(), flush=True)
            torch.save(dict(before=before, z=z, a=a, outs=outs, actual=actual, x=xx), directory / f"{i}.pt")
    print(arm, "cached", flush=True)


if __name__ == "__main__":
    main(sys.argv[2])
