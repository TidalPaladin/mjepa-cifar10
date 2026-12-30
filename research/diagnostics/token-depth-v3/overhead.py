"""Measure full inference with and without last-visit feature alignment."""

import csv
import random

import torch
from common import load
from correct import adapt
from routed import Engine
from schedule import dest


ROOT = dest
CASES = ["1234", "123", "124", "1234-500", "1234-750", "123-750", "1234-late", "1234-early", "1234-625", "1234-875"]
maps = load(dest / "alignment.pt")
e = Engine()


def measure(x, case, mode):
    def step():
        z, hist = e.run(*e.start(x), case)
        if mode == "raw":
            return z
        with torch.autocast("cuda", enabled=False):
            return adapt(z.bfloat16().float(), hist, case.split("-")[0], maps)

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
    with (ROOT / "overhead.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["grid", "batch", "trial", "case", "mode", "increment_MiB", "median_ms", "mean_ms", "max_ms"])
        for batch in (32, 1, 512):
            for grid in (14, 16):
                x = torch.randn(batch, 3, grid * 4, grid * 4, device="cuda")
                for trial in range(1, 2 if batch == 512 else 4):
                    order = [(k, m) for k in CASES for m in (["raw"] if k in ("1234", "124") else ["raw", "aligned"])]
                    random.Random(10 * grid + batch + trial).shuffle(order)
                    for k, mode in order:
                        w.writerow([grid, batch, trial, k, mode, *measure(x, k, mode)])
                        f.flush()
                print(grid, batch, flush=True)
