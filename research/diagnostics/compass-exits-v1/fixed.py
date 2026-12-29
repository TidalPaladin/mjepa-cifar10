"""Time fixed budgets with the same warm-up and shuffled evaluation batches."""

import json
import random
import time

import torch
from cache import dataset, model, root


@torch.inference_mode()
def main():
    m = model()
    images = torch.stack([x for x, _ in dataset()]).cuda()
    rng = random.Random(0)
    times = {k: [] for k in range(1, 5)}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for k in times:
            for x in (images[:512], images[4608:]):
                m(x, iterations=k)
        for _ in range(3):
            for k in rng.sample(list(times), 4):
                torch.cuda.synchronize()
                start = time.perf_counter()
                for x in images.split(512):
                    m(x, iterations=k)
                torch.cuda.synchronize()
                times[k].append((time.perf_counter() - start) * 200)
    (root / "fixed-times.json").write_text(json.dumps(times, indent=2))


if __name__ == "__main__":
    main()
