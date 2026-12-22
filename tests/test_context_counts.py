import pytest
import torch
from vit import ViTConfig

from mjepa_cifar10.context_counts import ContextCounts


@pytest.mark.parametrize("adaptive", [False, True])
def test_counts_actual_student_lengths(adaptive):
    student = ViTConfig(
        3,
        (4, 4),
        (32, 32),
        1,
        32,
        64,
        2,
        num_cls_tokens=1,
        num_register_tokens=7,
        adaptive_context=adaptive,
        dtype=torch.float32,
    ).instantiate()
    counts = ContextCounts()
    for batch, mask in [(3, torch.arange(64) < 32), (1, torch.arange(64) % 2 == 0)]:
        with counts.observe(student):
            output = student(torch.randn(batch, 3, 32, 32), mask.expand(batch, -1))
        counts.record(output.visual_tokens)
    metrics = counts.metrics()
    assert metrics["context/visible_tokens"] == 128
    assert metrics["context/encoded_tokens"] == (110 if adaptive else 128)
    assert metrics["context/reduction"] == pytest.approx(18 / 128 if adaptive else 0)
    assert metrics["context/examples"] == 4
    assert metrics["context/merged_examples"] == (3 if adaptive else 0)
