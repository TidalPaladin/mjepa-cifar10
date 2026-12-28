"""Measure physical compaction with identical dense outputs for all methods."""

import json
import random
import statistics
import sys
import time

import torch
from cache import dataset, model, old, root
from policy import adapt, score
from torch.nn import functional as F


def load():
    heads, scales = torch.load(root / "weights.pt", weights_only=True, map_location="cuda")
    sup = torch.load(old / "heads.pt", weights_only=True, map_location="cuda")
    thresholds = {
        "A": 0,
        **json.loads((root / "thresholds.json").read_text()),
        "S2.29": 0.975,
        "S3.08": 0.9977330267465732,
    }
    return heads, scales, sup, thresholds


def compute(z, prev, i, key, heads, scales, sup):
    kind = key[0]
    if i == 3 or kind == "A":
        return z, None, None
    q = heads[i]
    if kind == "S":
        logits = (z[:, 0] - sup["mu"][i]) @ sup["w"][i]
        return z, -(logits * sup["scales"][i]).softmax(-1).amax(1), None
    y = adapt(z, q) if kind in "DEFGHI" else z
    s, prev = score(kind, z, y, prev, q, scales)
    return y, s, prev


def infer(m, x, key, args, align=False, *, compute=compute):
    heads, scales, sup, thresholds = args
    threshold = thresholds[key] * (-1 if key[0] == "S" else 1)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if key == "A":
            f = m(x)
            return torch.cat([f.cls_tokens, f.visual_tokens], 1).float(), torch.full((len(x),), 4, device=x.device)
        h, _, rot = m._prepare_encoder(x)
        h = m._run_blocks(h, rot, 0, 4, 0)
    active = torch.arange(len(x), device=x.device)
    counts = torch.empty_like(active)
    out = torch.empty(len(x), h.shape[1] - 7, 384, device=x.device)
    prev = None
    for i in range(4):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = m._run_blocks(h, rot, 4, 6, i)
            a = m.output_norm(h)
        z = torch.cat([a[:, :1], a[:, 8:]], 1).float()
        y, s, prev = compute(z, prev, i, key, heads, scales, sup)
        if i < 3 and s is None:
            continue
        if align and i < 3:
            y = adapt(z, heads[i])
        out.index_copy_(0, active, y)
        counts.index_fill_(0, active, i + 1)
        if i == 3:
            break
        keep = (s > threshold).nonzero().flatten()
        if not len(keep):
            break
        h = h.index_select(0, keep)
        active = active.index_select(0, keep)
        if prev is not None:
            prev = prev.index_select(0, keep)
    return out, counts


@torch.inference_mode()
def main(*, root=root, load=load, infer=infer):
    m = model()
    args = load()
    val = dataset()
    images = torch.stack([x for x, _ in val]).cuda()
    for grid, batch in [(8, 512), (8, 32), (8, 128), (14, 32), (14, 128), (16, 32), (16, 128)]:
        primary = (grid, batch) == (8, 512)
        if ("large" in sys.argv) == primary:
            continue
        keys = [k for k in args[-1] if primary or k == "A" or k.endswith("2.29")]
        path = root / f"time-{grid}-{batch}.json"
        align = "control" in sys.argv
        if align:
            assert primary
            keys = [k for k in keys if k[0] in "ABCS"]
            path = root / "aligned-timing.json"
        x = (
            images
            if primary
            else F.interpolate(images[::10][:480], size=grid * 4, mode="bilinear", align_corners=False)
        )
        batches = x.split(batch)
        rows = {}
        expected = {}
        for k in keys:
            work = []
            with m.blocks[4].register_forward_pre_hook(lambda _, a: work.append(len(a[0]))):
                pairs = [infer(m, b, k, args, align) for b in batches]
            counts = torch.cat([c for _, c in pairs])
            assert sum(work) == counts.sum().item() and all(torch.isfinite(z).all() for z, c in pairs)
            expected[k] = counts
            if align:
                original = json.loads((root / "time-8-512.json").read_text())
                assert counts.bincount(minlength=5)[1:].tolist() == original[k]["hist"]
            elif primary:
                torch.save((torch.cat([z for z, _ in pairs]).cpu(), counts.cpu()), root / f"val-{k}.pt")
            rows[k] = dict(
                grid=grid,
                batch=batch,
                images=len(x),
                loops=sum(work) / len(x),
                hist=counts.bincount(minlength=5)[1:].tolist(),
                sweeps=[],
            )
            del pairs
        rng = random.Random(0)
        for trial in range(3):
            rng.shuffle(keys)
            for k in keys:
                torch.cuda.synchronize()
                start = time.perf_counter()
                c = [infer(m, b, k, args, align)[1] for b in batches]
                torch.cuda.synchronize()
                ts = rows[k]["sweeps"]
                ts.append((time.perf_counter() - start) * 1e6 / len(x))
                assert torch.equal(torch.cat(c), expected[k])
                rows[k]["us"] = statistics.median(ts)
            print(grid, batch, trial, flush=True)
            path.write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
