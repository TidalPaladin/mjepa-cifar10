"""Check compacted features against full passes and time fixed-budget readouts."""

import json
import random
import time

import torch
from cache import model
from readout import read, root
from run import inputs, load, route


@torch.inference_mode()
def main():
    mods, args = load()
    m = model()
    images = inputs()
    x = images[:512]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        exits = m.forward_iterations(x)
    full = [torch.cat((z.cls_tokens, z.visual_tokens), 1).float() for z in exits]
    for policy in ("I2.29", "S2.29"):
        for kind in "LCPD":
            z, c = route(m, x, policy, kind, mods, args)
            ref = torch.stack([read(t, i, kind, mods, args[0]) for i, t in enumerate(full)])
            expected = ref[c - 1, torch.arange(len(x), device="cuda")]
            cosine = torch.nn.functional.cosine_similarity(z, expected, dim=-1)
            print(policy, kind, float(cosine.mean()), float(cosine.min()), flush=True)
            assert cosine.mean() > 0.9999 and cosine.min() > 0.99

    def fixed(b, k):
        i = int(k[0]) - 1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f = m(b, iterations=i + 1)
        return read(torch.cat((f.cls_tokens, f.visual_tokens), 1).float(), i, k[1], mods, args[0])

    rng = random.Random(0)
    timing = {str(i) + a: [] for i in (1, 2, 3) for a in "RLCPD"}
    for k in timing:
        fixed(x, k)
        fixed(images[4608:], k)
    for _ in range(3):
        for k in rng.sample(list(timing), len(timing)):
            torch.cuda.synchronize()
            start = time.perf_counter()
            for b in images.split(512):
                fixed(b, k)
            torch.cuda.synchronize()
            timing[k].append((time.perf_counter() - start) * 200)
    (root / "fixed.json").write_text(json.dumps(timing, indent=2))


if __name__ == "__main__":
    main()
