import sys

import torch
from vit import ViTConfig

from mjepa_cifar10.refinement import RefineA


class Wrapper(torch.nn.Module):
    def __init__(self, m, n):
        super().__init__()
        self.m = m
        self.n = n

    def forward(self, x):
        return self.m(x, iterations=self.n).dense_features


torch.set_num_threads(2)
cfg = ViTConfig(
    in_channels=3,
    dtype=torch.float32,
    hidden_size=32,
    num_attention_heads=4,
    ffn_hidden_size=64,
    depth=12,
    img_size=[8, 8],
    patch_size=[4, 4],
    num_cls_tokens=1,
    num_register_tokens=1,
    specialize_global_token_norms=True,
    qk_normalization=True,
    norm_type="layernorm",
    layer_scale=0.1,
    residual_init="depth_scaled",
    activation="swiglu",
)
for k in sys.argv[1:]:
    m = RefineA(cfg).eval()
    m.convert(k)
    x = torch.rand(2, 3, 8, 8)
    for n in [1, 2] if k == "p3" else [2]:
        w = Wrapper(m, n)
        with torch.no_grad():
            a = w(x)
            b = torch.compile(w, backend="eager", fullgraph=True)(x)
            torch.testing.assert_close(a, b)
            ep = torch.export.export(w, (x,), strict=True)
            torch.testing.assert_close(a, ep.module()(x))
            print(k, n, "ok", flush=True)
