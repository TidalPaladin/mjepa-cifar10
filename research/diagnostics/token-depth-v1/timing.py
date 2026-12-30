"""GPU-resident image to dense output including top-k, scatter and random sampling."""

import csv
import random
import sys

import torch
from routed import Engine, dest, half, plans, static


ROOT = dest
CASES = [f"uniform{i}" for i in range(1, 5)] + list(plans) + list(half) + list(static)[:3]
e = Engine()
trial = int(sys.argv[2])
rng = random.Random(113 + trial)


def measure(x, case):
    def step():
        return e.run(*e.start(x), case)[0]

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
        if not case.startswith("random"):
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
    (ROOT / f"latency-{trial}.csv").open("w") as f,
):
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["grid", "batch", "case", "increment_MiB", "median_ms", "replay_ms"])
    for grid in (8,):
        for batch in (1, 32, 512):
            x = torch.randn(batch, 3, grid * 4, grid * 4, device="cuda")
            for k in rng.sample(list(CASES), len(CASES)):
                ms = measure(x, k)
                w.writerow([grid, batch, k, *ms])
                f.flush()
            print(grid, batch, flush=True)
