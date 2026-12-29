"""Time actual compacted inference and verify every budget decision."""

import json
import random
import time

import torch
from cache import model
from maps import methods, project
from maps import out as dest
from policy import adapt, score
from readout import root
from run import inputs, load


@torch.inference_mode()
def main():
    m = model()
    _, (heads, scales, sup, thresholds) = load()
    images = inputs()
    old = torch.load(root / "counts.pt", weights_only=True, map_location="cuda")

    weights = torch.load(dest / "weights.pt", map_location="cuda", weights_only=True)

    def route(x, tag):
        key, kind = tag.split("-")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h, _, rot = m._prepare_encoder(x)
            h = m._run_blocks(h, rot, 0, 4, 0)
        active = torch.arange(len(x), device=x.device)
        out = torch.empty(len(x), 66 if kind == "concat" else 65, 384, device=x.device)
        counts = torch.empty_like(active)
        for i in range(4):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = m._run_blocks(h, rot, 4, 6, i)
                a = m.output_norm(h)
            z = torch.cat((a[:, :1], a[:, 8:]), 1).float()
            if key == "A" and i < 3:
                continue
            mean = z[:, 1:].mean(1, keepdim=True)
            patches = adapt(z, heads[i])[:, 1:] if i < 3 else z[:, 1:]
            value = project(torch.cat([z[:, 0], mean[:, 0]], 1), i, kind, weights)
            out.index_copy_(0, active, torch.cat([value.reshape(len(z), -1, 384), patches], 1))
            counts.index_fill_(0, active, i + 1)
            if i == 3:
                break
            if key == "A":
                continue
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
    timing = {key + "-" + kind: [] for key in ("I2.29", "S2.29", "A") for kind in methods}
    for k in timing:
        key, kind = k.split("-")
        calls = []
        with m.blocks[4].register_forward_pre_hook(lambda mod, inputs: calls.append(len(inputs[0]))):
            parts = [route(b, k) for b in images.split(512)]
        c = torch.cat([pair[1] for pair in parts])
        assert torch.equal(c, old[key]) and sum(calls) == int(c.sum())
        if kind == "concat":
            ref = parts[0][0][:, -64:].clone()
        else:
            assert torch.equal(ref, parts[0][0][:, -64:])
        del parts
        print(k, "verified", flush=True)
    for _ in range(3):
        for k in rng.sample(list(timing), len(timing)):
            torch.cuda.synchronize()
            start = time.perf_counter()
            for b in images.split(512):
                route(b, k)
            torch.cuda.synchronize()
            timing[k].append((time.perf_counter() - start) * 200)
        (dest / "times.json").write_text(json.dumps(timing, indent=2))
        print("sweep", _, flush=True)


if __name__ == "__main__":
    main()
