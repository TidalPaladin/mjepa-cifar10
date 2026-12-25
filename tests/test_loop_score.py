import pytest

from mjepa_cifar10.research.metrics import MetricPoint
from scripts.loop_score import compare, score


def test_fixed_threshold_and_censoring():
    run = score([MetricPoint(435, 3.0, 0.87), MetricPoint(870, 8.0, 0.877), MetricPoint(1305, 13.0, 0.94)])
    assert run["seconds"] == 8.0
    assert run["step"] == 870
    censored = score([MetricPoint(435, 3.0, 0.8768)])
    assert censored["seconds"] is None
    assert not compare([run], [censored], 0.47)["passes"]
    assert compare([run], [run], 0.47)["passes"]
    assert not compare([run], [run], 0.44)["passes"]
    with pytest.raises(ValueError):
        compare([run, run], [run], 0.47)
