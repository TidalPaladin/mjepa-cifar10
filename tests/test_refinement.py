import pytest
import torch
from vit import ViTConfig

from mjepa_cifar10.refinement import RefineA


@pytest.mark.parametrize("case", ["p1", "p2", "p3", "p4", "p5", "p6", "r3"])
def test_conversion(case):
    torch.manual_seed(1)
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
    m = RefineA(cfg).eval()
    x = torch.randn(2, 3, 8, 8)
    ref = m(x).dense_features.detach()
    m.convert(case)
    assert torch.equal(m(x, iterations=1).dense_features, ref)
    assert torch.equal(m(x, last_iteration_gain=0.0).dense_features, ref)
    if case == "p5":
        assert torch.equal(m(x).dense_features, ref)
    out = m(x).dense_features
    out[..., 0].sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.extra.parameters())
    if case == "p5":
        with torch.no_grad():
            for name, p in m.extra.named_parameters():
                if "gate" in name:
                    p.fill_(0.1)
        m.zero_grad()
        m(x).dense_features[..., 0].sum().backward()
    assert not [n for n, p in m.extra.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
    clone = RefineA(cfg).eval()
    clone.convert(case)
    clone.load_state_dict(m.state_dict())
    assert torch.equal(m(x).dense_features, clone(x).dense_features)
