"""Fixed-depth inference only. No claims of semantic transfer across resolutions."""

import json
import random
import statistics
import time

import torch
from cache import model, root


@torch.inference_mode()
def main():
    torch.manual_seed(0)
    m = model()
    rng = random.Random(0)
    result = {}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for grid in (8, 14, 16):
            x = torch.randn(128, 3, 4 * grid, 4 * grid, device="cuda")
            for _ in range(8):
                assert torch.isfinite(m(x).dense_features).all()
            times = {i: [] for i in range(1, 5)}
            for _ in range(5):
                for k in rng.sample(list(times), 4):
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    for _ in range(10):
                        m(x, iterations=k)
                    torch.cuda.synchronize()
                    times[k].append((time.perf_counter() - t) * 1e6 / 1280)
            result[grid] = dict(sweeps=times, median_us={k: statistics.median(v) for k, v in times.items()})
    (root / "grids.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
