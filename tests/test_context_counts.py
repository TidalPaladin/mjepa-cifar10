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
        dtype=torch.float32,
    ).instantiate()
    counts = ContextCounts()
    for batch, mask in [(3, torch.arange(64) < 32), (1, torch.arange(64) % 2 == 0)]:
        # Simulate a shortened sequence and restored output without the experimental ViT branch.
        if adaptive and batch == 3:
            mask = torch.arange(64) < 26
        with counts.observe(student):
            output = student(torch.randn(batch, 3, 32, 32), mask.expand(batch, -1))
        counts.record(torch.nn.functional.pad(output.visual_tokens, (0, 0, 0, 32 - output.visual_tokens.size(1))))
    metrics = counts.metrics()
    assert metrics["context/visible_tokens"] == 128
    assert metrics["context/encoded_tokens"] == (110 if adaptive else 128)
    assert metrics["context/reduction"] == pytest.approx(18 / 128 if adaptive else 0)
    assert metrics["context/examples"] == 4
    assert metrics["context/merged_examples"] == (3 if adaptive else 0)


def test_recurrent_counts_are_example_weighted():
    student = ViTConfig(
        3, (4, 4), (32, 32), 2, 32, 64, 2, dtype=torch.float32, recurrent_blocks=1, recurrent_iterations=4
    ).instantiate()
    counts = ContextCounts()
    for batch, k in [(3, 1), (1, 4)]:
        with counts.observe(student):
            output = student(torch.randn(batch, 3, 32, 32), iterations=k)
        counts.record(output.visual_tokens)
    assert counts.metrics()["context/mean_iterations"] == 1.75
    assert counts.metrics()["context/mean_blocks"] == 2.75


def test_count_core_before_independent_suffix():
    student = ViTConfig(
        3,
        (4, 4),
        (32, 32),
        8,
        32,
        64,
        2,
        dtype=torch.float32,
        recurrent_blocks=2,
        recurrent_iterations=3,
        recurrent_suffix_blocks=2,
        separate_iteration_norms=True,
    ).instantiate()
    counts = ContextCounts()
    with counts.observe(student):
        output = student(torch.randn(2, 3, 32, 32))
    counts.record(output.visual_tokens)
    assert counts.metrics()["context/mean_iterations"] == 3
    assert counts.metrics()["context/mean_blocks"] == 12
