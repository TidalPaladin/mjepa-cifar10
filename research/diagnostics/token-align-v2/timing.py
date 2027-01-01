"""Paired CUDA graph replay timing for complete encoder and readout."""

import csv
import random
import statistics

import torch
from age import bundle, correct, dest, methods
from common import load
from core import Encoder, arm, ck, old


@torch.no_grad()
def main():
    e = Encoder(ck)
    maps = bundle()
    pooled = load(old / f"{arm}-unlabeled.pt")

    def measure(x, path, key):
        def step():
            z, hist = e.run(*e.start(x), path)
            v = z[:, 8:]
            p = (z[:, 0] + v.mean(1)) * 0.5
            if key != "raw" and path != "1234":
                p = p @ pooled["proj"] + pooled["bias"]
            return p, correct(v, hist, path, maps, key)

        for _ in range(3):
            y = step()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = step()
        graph.replay()
        torch.testing.assert_close(out, y, atol=0, rtol=0)
        assert all(t.isfinite().all() for t in out)
        events = [torch.cuda.Event(enable_timing=True) for _ in range(32)]
        events[0].record()
        for event in events[1:]:
            graph.replay()
            event.record()
        stream.synchronize()
        return statistics.median(a.elapsed_time(b) for a, b in zip(events, events[1:]))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with (
        torch.cuda.stream(stream),
        torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False),
        (dest / f"{arm}-dual-time.csv").open("w") as f,
    ):
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("arm", "grid", "batch", "trial", "path", "method", "ms"))
        for grid in [14, 16]:
            for batch in [1, 32]:
                x = torch.randn(batch, 3, grid * 4, grid * 4, device="cuda")
                cases = [(p, k) for p in ["1", "12", "1234-500", "1234-750"] for k in methods] + [("1234", "raw")]
                for trial in range(3):
                    random.Random(123 + trial).shuffle(cases)
                    for p, k in cases:
                        writer.writerow((arm, grid, batch, trial, p, k, measure(x, p, k)))
                    f.flush()
                    print(grid, batch, trial)


if __name__ == "__main__":
    main()
