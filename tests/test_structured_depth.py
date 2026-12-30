import pytest
import torch
from vit import ViTConfig

from mjepa_cifar10.structured_depth import StructuredJ, selections


@pytest.mark.parametrize("case", list("bcdefg"))
def test_row_budget(case):
    rows = selections(case, 512, torch.device("cpu"))
    assert len(rows) == (8 if case == "b" else 4)
    if case in "de":
        assert rows[0] is None
    if case == "d":
        assert rows[-1] is None
    if case == "e":
        assert all(
            a is not None and b is not None and set(b.tolist()) <= set(a.tolist()) for a, b in zip(rows[1:], rows[2:])
        )
        assert rows[-1] is not None and 400 < len(rows[-1]) < 420
    active = sum(512 if i is None else len(i.unique()) for i in rows)
    assert abs(active / 512 / len(rows) * (0.95 if case in "fg" else 1) - 0.90) < 0.004


@pytest.mark.parametrize("case", list("abcdefg"))
def test_training_paths(case):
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
        separate_iteration_norms=True,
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
    m = StructuredJ(cfg)
    m.configure(case)
    x = torch.randn(32, 3, 8, 8)
    raw = cfg.instantiate().eval()
    raw.load_state_dict(m.state_dict())
    assert torch.equal(m.eval()(x).dense_features, raw(x).dense_features)
    z = m.train()(x, patch_indices=torch.rand(32, 4).argsort(dim=1)[:, :2]).dense_features
    z[..., 0].sum().backward()
    assert all(
        p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0
        for p in m.iteration_params.parameters()
    )


def test_skip_is_identity_and_no_amplification():
    from mjepa_cifar10.structured_depth import merge

    x = torch.ones(4, 2, 3)
    idx = torch.tensor([3, 1])
    assert torch.equal(merge(x, idx, x[idx] * 2, False)[:, 0, 0], torch.tensor([1.0, 2.0, 1.0, 2.0]))
    assert torch.equal(merge(x, idx, x[idx] * 2, True)[:, 0, 0], torch.tensor([1.0, 3.0, 1.0, 3.0]))


def test_combined_paths():
    torch.manual_seed(42)
    first, second, third, last = selections("g", 512, torch.device("cpu"))
    assert first is None and second is not None and third is not None and last is not None
    s, t, final_rows = map(lambda v: set(v.tolist()), (second, third, last))
    assert len(final_rows) == 485
    assert len(t - final_rows) == 9 and len(s - final_rows) == 18 and (t - final_rows) < (s - final_rows)
    assert len(final_rows - s) == len(final_rows - t) == 27 and final_rows - s != final_rows - t
    assert len(set(range(512)) - (final_rows | s | t)) == 9
