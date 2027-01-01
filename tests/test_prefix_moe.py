import pytest
import torch
from vit.fused import NormMLP

from mjepa_cifar10.prefix_moe import PrefixExperts


@pytest.mark.parametrize("shared", [True, False])
def test_prefix(shared):
    base = NormMLP(32, 64, activation="swiglu", dropout=0, num_global_tokens=2)
    bank = PrefixExperts(base, 4, shared)
    x = torch.randn(3, 9, 32, requires_grad=True)
    y = bank(x)
    assert y.shape == x.shape
    (y.square().mean() + 0.01 * bank.balance).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in bank.parameters())
    assert bank.router.weight.grad is not None
    assert bank.router.weight.grad.norm() > 0
    torch.testing.assert_close(bank.loads.sum(), torch.tensor(1.0))
    with torch.no_grad():
        bank.router.weight.zero_()
        bank.eval()
        actual = bank(x)
        z = base._normalize_input(x, None, None)
        expected = 0
        for up, down in [(bank.up[0], bank.down[0])] + ([(base.fc1, base.fc2)] if shared else []):
            u, g = up(z).chunk(2, -1)
            expected = expected + down(u * torch.nn.functional.silu(g))
        torch.testing.assert_close(actual, expected)
