"""Paired CUDA graph replay timing for complete encoder and readout."""

import csv
import random
import statistics

import torch
from common import load
from core import Encoder, arm, ck, old, root, sha
from policy import read


@torch.no_grad()
def main():
    e = Encoder(ck)
    raw = load(root / f"{arm}-maps.pt")
    assert raw["sha"] == sha
    maps = raw["maps"]
    pooled = load(old / f"{arm}-unlabeled.pt")

    def measure(x, path, key):
        def step():
            z = e.run(*e.start(x), path)[0]
            return read(z, maps["r32" if key == "raw" else key][1], pooled, "1234" if key == "raw" else path)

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
        (root / f"{arm}-dual-time.csv").open("w") as f,
    ):
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("arm", "grid", "batch", "trial", "path", "method", "ms"))
        for grid in [14, 16]:
            for batch in [1, 32]:
                x = torch.randn(batch, 3, grid * 4, grid * 4, device="cuda")
                cases = [(p, k) for p in ["1", "12", "1234-500", "1234-750"] for k in ("raw", "r32", "r64")] + [
                    ("1234", "raw")
                ]
                for trial in range(3):
                    random.Random(123 + trial).shuffle(cases)
                    for p, k in cases:
                        writer.writerow((arm, grid, batch, trial, p, k, measure(x, p, k)))
                    f.flush()
                    print(grid, batch, trial)


if __name__ == "__main__":
    main()
