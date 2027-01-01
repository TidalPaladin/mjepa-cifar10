import copy
import json
from pathlib import Path

import torch


@torch.no_grad()
def measure(m, p, k, val, batch):
    student = copy.deepcopy(m)
    student.load_state_dict(torch.load(p, weights_only=True, mmap=True, map_location="cpu")["backbone"])
    torch.manual_seed(2027)

    def routes(model, x, idx=None):
        found = []

        def record(mod, inp, out):
            found.append(out.float().view(len(x), -1, out.size(1)).argmax(-1))

        with model.get_block(3).mlp.router.register_forward_hook(record), torch.autocast("cuda", torch.bfloat16):
            h, _, r = model._prepare_encoder(x, patch_indices=idx)
            model._run_blocks(h, r, 0, 4, 0)
        assert len(found) == 1
        return found[0]

    rows = []
    for start in range(0, len(val), 250):
        x = batch(val[start : start + 250])
        idx = m.create_mask(x, 0.5, 2, roll=True).view(len(x), 64).nonzero()[:, 1].view(len(x), 32)
        a = routes(m, x)
        b = routes(student, x, idx)
        c = routes(m, x.flip(-1))[:, 8:].view(-1, 8, 8).flip(2).flatten(1)
        e = routes(m, x, idx)
        f = routes(m, x * 0.9)
        v = a[:, 8:]
        patches = x.unfold(2, 4, 4).unfold(3, 4, 4).permute(0, 2, 3, 1, 4, 5).reshape(len(x), 64, 3, 4, 4)
        texture = patches.diff(dim=-1).abs().mean((2, 3, 4)) + patches.diff(dim=-2).abs().mean((2, 3, 4))
        rows.append([a, b, c, e, f, idx, texture])
    a, b, c, e, f, idx, tex = [torch.cat(z) for z in zip(*rows)]
    v = a[:, 8:]
    q = v.gather(1, idx)

    def match(x, y):
        return (x == y).float().mean().item()

    def share(x):
        return (x.flatten().bincount(minlength=m.get_block(3).mlp.count) / x.numel()).tolist()

    stats = dict(
        cls=share(a[:, 0]),
        registers=share(a[:, 1:8]),
        visual=share(v),
        student_visual=share(b[:, 8:]),
        teacher_student=match(q, b[:, 8:]),
        masked=match(q, e[:, 8:]),
        mirror=match(v, c),
        unrelated_mirror=match(v, c.roll(1, 0)),
        photometric=match(v, f[:, 8:]),
        texture=[tex[v == i].mean().item() if (v == i).any() else None for i in range(m.get_block(3).mlp.count)],
    )
    Path(__file__).with_name(k + "-routes.json").write_text(json.dumps(stats, indent=2))
