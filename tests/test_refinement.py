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


@pytest.mark.parametrize("case,start,passes", [("r2", 8, 2), ("r3", 4, 2), ("r4", 4, 3)])
def test_continuation_execution(case, start, passes):
    torch.manual_seed(19)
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
    indices = torch.tensor([[3, 0], [2, 1]])
    baseline = m(x, patch_indices=indices).dense_features
    m.convert(case)
    assert torch.equal(m(x, patch_indices=indices, last_iteration_gain=0.0).dense_features, baseline)
    h, _, r = m._prepare_encoder(x, patch_indices=indices)
    h = m._run_blocks(h, r, 0, start, 0)
    exits = m.forward_iterations(x, patch_indices=indices)
    assert len(exits) == passes
    for i, out in enumerate(exits, 1):
        h = m._run_blocks(h, r, start, start + 4, 0)
        expected = m.output_norm(m._run_blocks(h, r, start + 4, 12, 0))
        torch.testing.assert_close(out.dense_features, expected, rtol=0, atol=0)
        assert torch.equal(m(x, iterations=i, patch_indices=indices).dense_features, expected)
    with pytest.raises(ValueError):
        m(x, iterations=passes + 1)
    exits[-1].dense_features[..., 0].sum().backward()
    assert len(m.extra) == (passes - 1) * sum(
        1
        for b in m.blocks[start : start + 4]
        for n, _ in b.named_parameters()
        if "norm" in n or n.startswith("layer_scale_")
    )
    assert all(p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0 for p in m.extra.parameters())
