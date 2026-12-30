"""Sparse queries with dense K/V memory and nested visual budgets on J."""

import copy
import math
from pathlib import Path

import torch
from common import load, model
from schedule import budget, cases
from torch.nn import functional as F
from vit.attention import project_token_specialized_qkv_packed


def compact(b, h, r, idx, gain):
    a = b.self_attention
    assert a.visual_qkv_proj is None
    q, k, v = project_token_specialized_qkv_packed(
        h,
        8,
        a.qkv_proj.weight,
        None,
        None,
        None,
        a.norm.weight,
        a.norm.bias,
        a.visual_norm.weight,
        a.visual_norm.bias,
        True,
        32,
        a.norm.eps,
        a.q_norm.weight,
        a.q_norm.bias,
        a.k_norm.weight,
        a.k_norm.bias,
        True,
        a.q_norm.eps,
        True,
        r,
    )
    q = q.gather(2, idx[:, None, :, None].expand(-1, 12, -1, 32))
    att = F.scaled_dot_product_attention(q, k, v, enable_gqa=True).transpose(1, 2).flatten(2)
    ix = idx[:, :, None].expand(-1, -1, 384)
    t = h.gather(1, ix) + b.layer_scale_attn(a.out_proj(att) * gain)
    t = b._mlp_residual(t, None, gain)
    return h.scatter(1, ix, t)


class Engine:
    def __init__(self):
        self.m = model()
        self.blocks = []
        for i, group in enumerate(self.m.iteration_params):
            original = self.m.blocks[4 + i % 2]
            b = copy.deepcopy(original)
            b.load_state_dict({k.replace("__", "."): p for k, p in group.named_parameters()}, strict=False)
            b.self_attention.qkv_proj = original.self_attention.qkv_proj
            b.self_attention.out_proj = original.self_attention.out_proj
            b.mlp.fc1, b.mlp.fc2 = original.mlp.fc1, original.mlp.fc2
            self.blocks.append(b)
        self.linear = []
        for weights in load(Path("/mnt/data/token-depth-v1/linear.pt")):
            g = torch.nn.Linear(384, 1).cuda()
            g.load_state_dict(weights)
            self.linear.append(g.eval().requires_grad_(False))

    def start(self, x):
        h, _, r = self.m._prepare_encoder(x)
        return self.m._run_blocks(h, r, 0, 6, 0), r

    def out(self, h):
        z = self.m.output_norm(h)
        return torch.cat((z[:, :1], z[:, 8:]), 1)

    def run(self, h, r, case, check=False):
        path = case.split("-")[0]
        glob = torch.arange(8, device=h.device).expand(len(h), -1)
        vis = torch.arange(h.size(1) - 8, device=h.device).expand(len(h), -1)
        hist = []
        for i, (digit, n) in enumerate(zip(path[1:], budget(case, h.size(1) - 8), strict=True)):
            slot = int(digit) - 2
            if n < h.size(1) - 8:
                if n < vis.size(1):
                    x = h[:, 8:].gather(1, vis[:, :, None].expand(-1, -1, 384))
                    scores = self.linear[min(i, 2)](
                        F.normalize(self.m.output_norm(x).float(), dim=-1) * 384**0.5
                    ).squeeze(-1)
                    vis = vis.gather(1, scores.topk(n).indices)
                idx = torch.cat([glob, vis + 8], 1)
            hist.append(vis)
            for j in range(2):
                b = self.blocks[2 * slot + j]
                gain = math.sqrt((5 + j) / (5 + j + 2 * (i + 1)))
                if n == h.size(1) - 8:
                    t = b(h, r[4 + j], None, gain)
                else:
                    t = compact(b, h, r[4 + j], idx, gain)
                    if check:
                        mask = torch.zeros_like(h[:, :, 0], dtype=torch.bool).scatter_(1, idx, True)
                        ref = b(h, r[4 + j], None, gain)
                        assert torch.equal(t[~mask], h[~mask])
                        assert F.cosine_similarity(t[mask].float(), ref[mask].float()).min() > 0.999
                if check:
                    assert (t[:, :8] != h[:, :8]).any(-1).all() and vis.shape[1] == n
                h = t
        return self.out(h), hist


if __name__ == "__main__":
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        e = Engine()
        for grid in (8, 14, 16):
            h, r = e.start(torch.randn(4, 3, grid * 4, grid * 4, device="cuda"))
            for case in cases:
                z, hist = e.run(h, r, case, check=True)
                assert z.isfinite().all()
                if case in ("1", "12", "123", "1234"):
                    ref = h
                    for i in range(1, len(case)):
                        ref = e.m._run_blocks(ref, r, 4, 6, i)
                    torch.testing.assert_close(z, e.out(ref), atol=0, rtol=0)
            print(grid, len(cases), "passed", flush=True)
