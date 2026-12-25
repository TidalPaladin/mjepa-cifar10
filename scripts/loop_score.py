"""Score completed matched pretraining curves at the frozen NorMuon target."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean

from mjepa_cifar10.research.metrics import LOOP_REFERENCE_PEAK, passes_loop_screen
from mjepa_cifar10.research.summary import load_metric_points_file


def score(points):
    if not points or any(
        not (0 <= p.accuracy <= 1 and math.isfinite(p.active_seconds) and p.active_seconds > 0) for p in points
    ):
        raise ValueError("Missing or invalid validation metrics")
    if any(a.step >= b.step or a.active_seconds >= b.active_seconds for a, b in zip(points, points[1:])):
        raise ValueError("Expected increasing steps and active times")
    hit = next((p for p in points if p.accuracy >= LOOP_REFERENCE_PEAK * 0.95), None)
    return dict(
        peak=max(p.accuracy for p in points),
        final=points[-1].accuracy,
        seconds=hit.active_seconds if hit else None,
        step=hit.step if hit else None,
    )


def compare(baseline, candidate, reduction):
    if len(baseline) != len(candidate) or len(baseline) not in (1, 3):
        raise ValueError("Provide a seed-0 screen or three matched pairs")
    diff = {k: mean(c[k] - b[k] for b, c in zip(baseline, candidate, strict=True)) for k in ("peak", "final")}
    ratio = None
    if all(row["seconds"] is not None for row in baseline + candidate):
        ratio = mean(r["seconds"] for r in candidate) / mean(r["seconds"] for r in baseline)
    passes = passes_loop_screen(reduction, diff["peak"], diff["final"], ratio)
    return dict(
        passes=passes,
        phase="screen" if len(baseline) == 1 else "confirmation",
        mean_accuracy_difference=diff,
        time_ratio=ratio,
        parameter_reduction=reduction,
        baseline=baseline,
        candidate=candidate,
    )


def read_curve(path):
    points = load_metric_points_file(path)
    if [p.step for p in points if p.step] != list(range(435, 17401, 435)):
        raise ValueError(f"Expected all 40 CIFAR-10 validation points in {path}")
    return score([p for p in points if p.step])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, nargs="+", required=True, help="Metric files in seed order")
    parser.add_argument("--candidate", type=Path, nargs="+", required=True, help="Metric files in seed order")
    parser.add_argument("--parameters", type=int, nargs=2, required=True, metavar=("BASELINE", "CANDIDATE"))
    args = parser.parse_args()
    result = compare(
        [read_curve(p) for p in args.baseline],
        [read_curve(p) for p in args.candidate],
        1 - args.parameters[1] / args.parameters[0],
    )
    print(json.dumps(result, indent=2, allow_nan=False))
