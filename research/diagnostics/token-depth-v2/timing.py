"""GPU-resident image to dense output including top-k, scatter and random sampling."""

import csv
import random

import torch
from routed import Engine
from schedule import budget, cases, dest, uniform


ROOT = dest
CASES = uniform + cases
e = Engine()


def measure(x, case):
    def step():
        return e.run(*e.start(x), case)[0]

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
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
        assert output.isfinite().all() and output.shape == (len(x), 1 + (x.shape[-1] // 4) ** 2, 384)
        if not case.startswith("R"):
            torch.testing.assert_close(target, output, atol=0, rtol=0)
        values = []
        for call in (graph.replay,):
            for _ in range(1):
                call()
            events = [torch.cuda.Event(enable_timing=True) for _ in range(8 if len(x) == 512 else 21)]
            events[0].record()
            for event in events[1:]:
                call()
                event.record()
            s.synchronize()
            times = torch.tensor([a.elapsed_time(b) for a, b in zip(events, events[1:])])
            values.extend([times.median().item(), times.mean().item(), times.max().item()])
    return extra, *values


with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
    for grid in (14, 16, 8):
        for batch in (32, 1, 512):
            x = torch.randn(batch, 3, grid * 4, grid * 4, device="cuda")
            for trial in range(1, 4):
                p = ROOT / f"timing-{grid}-{batch}-{trial}.csv"
                if p.exists() and len(p.read_text().splitlines()) == len(CASES) + 1:
                    continue
                rng = random.Random(113 + trial + grid * 1000 + batch)
                with p.open("w") as f:
                    w = csv.writer(f, lineterminator="\n")
                    w.writerow(
                        ["grid", "batch", "trial", "case", "counts", "increment_MiB", "median_ms", "mean_ms", "max_ms"]
                    )
                    for k in rng.sample(CASES, len(CASES)):
                        ms = measure(x, k)
                        counts = "-".join(map(str, (grid**2, *budget(k, grid**2))))
                        w.writerow([grid, batch, trial, k, counts, *ms])
                        f.flush()
                print(grid, batch, trial, flush=True)
