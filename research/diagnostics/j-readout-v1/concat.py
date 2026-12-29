"""Exploratory control. Keep raw CLS and patch mean and return original linear-adapted patches."""

import json
import random
import time

import torch
from cache import model
from policy import adapt, score
from readout import root
from run import inputs, load


@torch.inference_mode()
def main():
    m = model()
    _, (heads, scales, sup, thresholds) = load()
    images = inputs()
    old = torch.load(root / "counts.pt", weights_only=True, map_location="cuda")

    def route(x, key):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h, _, rot = m._prepare_encoder(x)
            h = m._run_blocks(h, rot, 0, 4, 0)
        active = torch.arange(len(x), device=x.device)
        out = torch.empty(len(x), 66, 384, device=x.device)
        counts = torch.empty_like(active)
        for i in range(4):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = m._run_blocks(h, rot, 4, 6, i)
                a = m.output_norm(h)
            z = torch.cat((a[:, :1], a[:, 8:]), 1).float()
            mean = z[:, 1:].mean(1, keepdim=True)
            patches = adapt(z, heads[i])[:, 1:] if i < 3 else z[:, 1:]
            out.index_copy_(0, active, torch.cat([z[:, :1], mean, patches], 1))
            counts.index_fill_(0, active, i + 1)
            if i == 3:
                break
            if key[0] == "S":
                logits = (z[:, 0] - sup["mu"][i]) @ sup["w"][i]
                keep = (logits * sup["scales"][i]).softmax(-1).amax(1) < thresholds[key]
            else:
                s, _ = score("I", z, None, None, heads[i], scales)
                keep = s > thresholds[key]
            keep = keep.nonzero().flatten()
            if not len(keep):
                break
            h = h.index_select(0, keep)
            active = active.index_select(0, keep)
        return out, counts

    rng = random.Random(0)
    timing = {key: [] for key in ("I2.29", "S2.29")}
    for k in timing:
        c = torch.cat([route(b, k)[1] for b in images.split(512)])
        assert torch.equal(c, old[k])
    for _ in range(3):
        for k in rng.sample(list(timing), 2):
            torch.cuda.synchronize()
            start = time.perf_counter()
            for b in images.split(512):
                route(b, k)
            torch.cuda.synchronize()
            timing[k].append((time.perf_counter() - start) * 200)
    (root / "concat.json").write_text(json.dumps(timing, indent=2))


if __name__ == "__main__":
    main()
