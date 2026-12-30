"""Recheck both block-eight means with the historical 45k split."""

import json

import torch
import torch.nn.functional as F
from common import dataset, ids, model, name, root, step, trace
from probe import fit


@torch.inference_mode()
def main():
    m = model()
    ds = dataset()
    ii = ids + list(ds.indices)
    y = torch.tensor(ds.dataset.targets, device="cuda")[ii]
    parts = []
    for j in range(0, len(ii) if name == "J" else 500, 500):
        x = torch.stack([ds.dataset[int(i)][0] for i in ii[j : j + 500]]).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if j == 0:
                ref = trace(m, x)
                for k in range(4):
                    calls = []
                    hooks = [b.register_forward_pre_hook(lambda *_: calls.append(1)) for b in m.blocks]
                    h, _, r = m._prepare_encoder(x)
                    h = m._run_blocks(h, r, 0, 4, 0)
                    for i in range(k + 1):
                        h, z = step(m, h, r, i)
                    for handle in hooks:
                        handle.remove()
                    assert len(calls) == 6 + 2 * k
                    torch.testing.assert_close(z, ref[k], rtol=0, atol=0)
            if name != "J":
                return
            h, _, r = m._prepare_encoder(x)
            h = m._run_blocks(h, r, 0, 4, 0)
            for i in range(2):
                h, z = step(m, h, r, i)
            parts.append(torch.stack([F.layer_norm(h[:, 8:].float(), (384,)).mean(1), z[:, 1:].float().mean(1)]))
    a = torch.cat(parts, 1)
    u, w = fit(a[:, :45000], y[:45000])
    acc = (((a[:, 45000:] - u) @ w).argmax(-1) == y[45000:]).double().mean(1) * 100
    print(acc)
    (root / "anchors.json").write_text(json.dumps(acc.tolist()))


if __name__ == "__main__":
    main()
