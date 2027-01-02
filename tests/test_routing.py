from contextlib import ExitStack
from typing import cast

import pytest
import torch
from vit import ViTConfig
from vit.fused import NormMLP

from mjepa_cifar10.routing import ExpertChoice, ReuseBank, ReuseViT, install_choice


def test_choice():
    bank = ExpertChoice(NormMLP(32, 64, activation="swiglu", dropout=0), 4)
    x = torch.randn(3, 40, 32)
    with torch.no_grad():
        bank.router.weight.zero_()
        for i, layer in enumerate(bank.down):
            layer.weight.zero_()
            layer.bias.fill_(i + 1)
    y = bank(x)
    assert (y[:, :, 0] != 0).sum(1).tolist() == [10] * 3
    assert (y[y != 0] == 2.5).all()
    assert bank.multiplicity.sum(1).tolist() == [40] * 3
    torch.nn.init.normal_(bank.router.weight, std=0.02)
    y = bank(x)
    torch.testing.assert_close(y[:1], bank(x[:1]))
    y.square().mean().backward()
    assert bank.router.weight.grad is not None and bank.router.weight.grad.norm() > 0


def test_reuse():
    torch.manual_seed(17)
    cfg = ViTConfig(
        in_channels=3,
        dtype=torch.float32,
        hidden_size=32,
        num_attention_heads=4,
        pos_enc="rope",
        rope_variant="compass",
        ffn_hidden_size=64,
        depth=6,
        recurrent_blocks=2,
        recurrent_iterations=4,
        separate_iteration_norms=False,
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
        drop_path_rate=0.1,
    )
    m = ReuseViT(cfg)
    x = torch.randn(12, 3, 8, 8)
    calls = []
    banks = [cast(ReuseBank, m.get_block(i).mlp) for i in (4, 5)]
    with ExitStack() as stack:
        for b in banks:
            stack.enter_context(b.router.register_forward_hook(lambda module, args, y: calls.append(y.shape)))
        y = m(x, patch_indices=torch.rand(12, 4).argsort(1)[:, :2]).dense_features
        assert len(calls) == 2 and all(s.numel() == 12 * 4 * 5 for s in calls)
        (y.square().mean() + 0.01 * sum(b.balance for b in banks)).backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for b in banks for p in b.parameters())
        m.eval()
        a = m(x).dense_features
        torch.testing.assert_close(m(x.flip(0)).dense_features.flip(0), a)
        assert len(calls) == 6
        m.reuse = False
        m(x)
        assert len(calls) == 14


@pytest.mark.parametrize("placement,suffix,calls", [("choice", 0, 1), ("core", 0, 4), ("suffix", 1, 1)])
def test_choice_placement(placement, suffix, calls):
    torch.manual_seed(17)
    cfg = ViTConfig(
        in_channels=3,
        dtype=torch.float32,
        hidden_size=32,
        num_attention_heads=4,
        pos_enc="rope",
        rope_variant="compass",
        ffn_hidden_size=64,
        depth=6,
        recurrent_blocks=2,
        recurrent_iterations=4,
        recurrent_suffix_blocks=suffix,
        separate_iteration_norms=True,
        img_size=[8, 8],
        patch_size=[4, 4],
        num_cls_tokens=1,
        num_register_tokens=3,
        specialize_global_token_norms=True,
        specialize_global_token_qkv_blocks=4,
        qk_normalization=True,
        norm_type="layernorm",
        layer_scale=0.1,
        residual_init="depth_scaled",
        activation="swiglu",
        drop_path_rate=0.1,
    )
    m = cfg.instantiate()
    install_choice(m, placement)
    bank = m.get_block(3 if placement == "choice" else 5).mlp
    assert isinstance(bank, ExpertChoice)
    x = torch.randn(12, 3, 8, 8)
    indices = []
    with bank.router.register_forward_hook(lambda mod, args, y: indices.append(y.size(1))):
        z = m(x).dense_features
        assert indices == [8] * calls
        z.square().mean().backward()
        for p in [*m.iteration_params.parameters(), *bank.parameters()]:
            assert p.grad is not None and p.grad.isfinite().all()
        assert bank.router.weight.grad is not None and bank.router.weight.grad.norm() > 0
        indices.clear()
        m.eval()
        exits = m.forward_iterations(x)
        assert len(indices) == (1 if placement == "choice" else 4)
        for i, v in enumerate(exits):
            torch.testing.assert_close(v.dense_features, m(x, iterations=i + 1).dense_features)
