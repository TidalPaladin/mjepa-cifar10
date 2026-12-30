"""Fixed-exit sensitivity check removing per-operation host dispatch via CUDA graphs."""

import json
import random
import statistics
import time

import torch
from common import images, load, model, name, pool, root
from policy import adapt


@torch.inference_mode()
def main():
    m = model()
    params, _, _ = load(root / "heads.pt")
    heads, _ = load(root / "weights.pt")
    x = images()

    def fixed(batch, k):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h, _, r = m._prepare_encoder(batch)
            h = m._run_blocks(h, r, 0, 4, 0)
            for i in range(k):
                a, b, n = (4, 6, i) if name == "J" else (4 + i * 2, 6 + i * 2, 0)
                h = m._run_blocks(h, r, a, b, n)
            z = m.output_norm(h)
        z = torch.cat([z[:, :1], z[:, 8:]], 1).bfloat16().float()
        return (pool(z) - params[2][0][k - 1]) @ params[2][1][k - 1], adapt(z, heads[k - 1] if k < 4 else None)[:, 1:]

    result = {}
    rng = random.Random(12)
    for bs in (1, 32, 512):
        buf = x[:bs].clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graphs = {}
        outputs = {}
        times = {i: [] for i in range(1, 5)}
        with torch.cuda.stream(stream):
            for k in times:
                start = time.perf_counter()
                for _ in range(4):
                    fixed(buf, k)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=stream):
                    outputs[k] = fixed(buf, k)
                graphs[k] = g
                buf.copy_(x[bs : 2 * bs])
                g.replay()
                for a, b in zip(outputs[k], fixed(buf, k)):
                    torch.testing.assert_close(a, b)
                torch.cuda.synchronize()
                print(bs, k, "setup", time.perf_counter() - start, flush=True)
            for _ in range(5):
                for k in rng.sample(list(times), 4):
                    loops = {1: 100, 32: 25, 512: 5}[bs]
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    for j in range(loops):
                        off = (j * bs) % (len(x) - bs)
                        buf.copy_(x[off : off + bs])
                        graphs[k].replay()
                    torch.cuda.synchronize()
                    times[k].append((time.perf_counter() - start) * 1e6 / (bs * loops))
        result[bs] = times
        print(name, bs, [round(statistics.median(v), 1) for v in times.values()], flush=True)
        (root / "replay.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
