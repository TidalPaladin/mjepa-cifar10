from copy import deepcopy

import pytest
import torch
from vit import ViTConfig

from mjepa_cifar10.streams import install_streams


@pytest.mark.parametrize("stream", ["mlp", "mhsa"])
def test_streams(stream):
    torch.manual_seed(4)
    cfg = ViTConfig(
        in_channels=3,
        patch_size=[4, 4],
        img_size=[16, 16],
        depth=6,
        hidden_size=64,
        ffn_hidden_size=128,
        num_attention_heads=4,
        num_cls_tokens=1,
        num_register_tokens=7,
        recurrent_blocks=2,
        recurrent_iterations=4,
        separate_iteration_norms=True,
        specialize_global_token_norms=True,
        specialize_global_token_qkv_blocks=4,
        qk_normalization=True,
        activation="swiglu",
        norm_type="layernorm",
        rope_variant="compass",
        layer_scale=0.1,
        residual_init="depth_scaled",
        dtype=torch.float32,
    )
    ref = cfg.instantiate().eval()
    m = deepcopy(ref)
    state = torch.get_rng_state()
    install_streams(m, stream)
    assert torch.equal(state, torch.get_rng_state())
    x = torch.randn(3, 3, 16, 16)
    for idx in (None, torch.arange(8).repeat(3, 1)):
        torch.testing.assert_close(
            m(x, patch_indices=idx).dense_features, ref(x, patch_indices=idx).dense_features, atol=1e-5, rtol=1e-4
        )
    m.train()
    z = m(x, patch_indices=idx).dense_features
    (z * torch.randn_like(z)).mean().backward()
    for name, p in m.named_parameters():
        if name.startswith(("blocks.", "iteration_params.")):
            assert p.grad is not None and p.grad.isfinite().all(), name
            if p.ndim == 2:
                assert p.grad.norm() > 0, name
    matrices = [p for n, p in m.named_parameters() if n.startswith("blocks.") and p.ndim == 2]
    assert len(matrices) == (40 if stream == "mlp" else 36)
    clone = deepcopy(ref)
    install_streams(clone, stream)
    clone.load_state_dict(m.state_dict(), strict=True)
