import json
import random
import statistics
import time

import torch
from common import model, name, root, trace


@torch.inference_mode()
def main():
    m = model()
    rng = random.Random(127)
    res = {}
    for g in (8, 14, 16):
        x = torch.randn(32, 3, g * 4, g * 4, device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):

            def run(k):
                h, _, r = m._prepare_encoder(x)
                h = m._run_blocks(h, r, 0, 4, 0)
                for i in range(k):
                    a, b, n = (4, 6, i) if name == "J" else (4 + i * 2, 6 + i * 2, 0)
                    h = m._run_blocks(h, r, a, b, n)
                return m.output_norm(h)

            y = run(4)
            torch.testing.assert_close(y, m(x).dense_features)
            ref0 = trace(m, x)
            times = {k: [] for k in (1, 2, 3, 4)}
            for k in times:
                a = run(k)
                torch.testing.assert_close(torch.cat([a[:, :1], a[:, 8:]], 1), ref0[k - 1])
                for _ in range(3):
                    run(k)
            for _ in range(5):
                for k in rng.sample(list(times), 4):
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    for j in range(10):
                        run(k)
                    torch.cuda.synchronize()
                    times[k].append((time.perf_counter() - start) * 1e6 / 320)
            res[g] = times
            print(g, [round(statistics.median(v), 2) for v in times.values()], flush=True)
    (root / "grid.json").write_text(json.dumps(res))


if __name__ == "__main__":
    main()
