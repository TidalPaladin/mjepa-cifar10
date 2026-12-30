"""Fixed full-gain encoder timing. No classifier, optimizer, host transfers or preprocessing."""

import csv
import random
from pathlib import Path

import torch
import yaml

from mjepa_cifar10.refinement import RefineA


ROOT = Path(__file__).resolve().parent
CASES = {"r0": 1, "r2-base": 1, "r2": 2, "r3-base": 1, "r3": 2, "r4-base": 1, "r4-mid": 2, "r4": 3}


def load(case):
    study = "compass-refine-v2" if case in {"r2", "r4"} else "compass-refine-v1-full"
    directory = Path("logs/research") / study / "runs" / f"pretrain-{case}-seed0"
    cfg = yaml.full_load((directory / "config.yaml").read_text())
    m = RefineA(cfg["backbone"], device=torch.device("cuda"))
    m.convert(case)
    ck = torch.load(directory / "checkpoint.pt", weights_only=True, mmap=True, map_location="cpu")
    assert ck["epoch"] == 49
    m.load_state_dict(ck["teacher"])
    return m.eval()


torch.manual_seed(0)
original = {k: load(k) for k in ("r0", "r2", "r3", "r4")}
models = {name: original[name[:2]] for name in CASES}
for m in [models["r2"], models["r4"]]:
    for grid in (8, 14, 16):
        x = torch.randn(8, 3, grid * 4, grid * 4, device="cuda")
        for idx in (None, torch.rand(8, grid * grid, device="cuda").argsort(1)[:, : grid * grid // 2].contiguous()):
            m.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                base = m(x, iterations=1, patch_indices=idx).dense_features
                y = m(x, patch_indices=idx).dense_features
                assert torch.equal(base, m(x, patch_indices=idx, last_iteration_gain=0.0).dense_features)
                assert torch.isfinite(y).all()
            y[..., 0].sum().backward()
            assert all(
                p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0 for p in m.extra.parameters()
            )
            assert all(p.grad is not None and p.grad.isfinite().all() for p in m.blocks.parameters())
            del y, base
        print("gradients", grid, flush=True)
for m in models.values():
    m.zero_grad(set_to_none=True)
    m.requires_grad_(False)

rng = random.Random(113)


def measure(x, case):
    def step():
        return models[case](x, iterations=CASES[case]).dense_features

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(5):
            step()
        s.synchronize()
        start = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        target = step()
        s.synchronize()
        extra = (torch.cuda.max_memory_allocated() - start) / 2**20
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=s):
            output = step()
        graph.replay()
        torch.testing.assert_close(target, output, atol=0, rtol=0)
        values = []
        for call in (step, graph.replay):
            for _ in range(3):
                call()
            events = [torch.cuda.Event(enable_timing=True) for _ in range(21)]
            events[0].record()
            for event in events[1:]:
                call()
                event.record()
            s.synchronize()
            times = torch.tensor([a.elapsed_time(b) for a, b in zip(events, events[1:])])
            values.append(times.median().item())
    return extra, *values


with (
    torch.inference_mode(),
    torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False),
    (ROOT / "latency.csv").open("w") as f,
):
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["grid", "batch", "case", "increment_MiB", "median_ms", "replay_ms"])
    for grid in (8, 14, 16):
        for batch in (1, 32, 512):
            x = torch.randn(batch, 3, grid * 4, grid * 4, device="cuda")
            for k in rng.sample(list(CASES), len(CASES)):
                ms = measure(x, k)
                w.writerow([grid, batch, k, *ms])
                f.flush()
            print(grid, batch, flush=True)
