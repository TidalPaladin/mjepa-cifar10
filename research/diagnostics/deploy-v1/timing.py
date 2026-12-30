import json
import random
import statistics
import time

import torch
from common import images, load, model, name, pool, root, step
from policy import adapt, score


@torch.inference_mode()
def main():
    m = model()
    images0 = images()
    heads, scale = load(root / "weights.pt")
    params, t, cuts = load(root / "heads.pt")
    ev = load(root / "evidence.pt")

    def run(x, key):
        fixed = key.startswith("F")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if key == "plain":
                return m(x)
            h, _, r = m._prepare_encoder(x)
            h = m._run_blocks(h, r, 0, 4, 0)
        active = torch.arange(len(x), device="cuda")
        out = torch.empty(len(x), 10, device="cuda")
        patch = torch.empty(len(x), 64, 384, device="cuda")
        count = torch.empty_like(active)
        for i in range(4):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h, z = step(m, h, r, i)
            if fixed and i + 1 != int(key[1]):
                continue
            z = z.bfloat16().float()
            pred = (pool(z) - params[2][0][i]) @ params[2][1][i]
            p = adapt(z, heads[i] if i < 3 else None)[:, 1:]
            if fixed:
                return pred, p
            out.index_copy_(0, active, pred)
            patch.index_copy_(0, active, p)
            count.index_fill_(0, active, i)
            if i == 3:
                break
            if key[0] == "S":
                s = -(((z[:, 0] - params[0][0][i]) @ params[0][1][i]) * t[i]).softmax(-1).amax(-1)
            else:
                s = score("I", z, None, None, heads[i], scale)[0]
            keep = (s > cuts[key]).nonzero().flatten()
            if not len(keep):
                break
            active = active.index_select(0, keep)
            h = h.index_select(0, keep)
        return out, patch, count

    keys = ["plain", *ev]
    result = {}
    rng = random.Random(13)
    rand = images0[torch.randperm(5000, device="cuda", generator=torch.Generator(device="cuda").manual_seed(28))]
    for bs, n in [(32, 32), (512, 4), (1, 64)]:
        result[bs] = {}
        batches = rand[: bs * n].split(bs)
        for key in keys:
            t0 = time.perf_counter()
            run(batches[0], key)
            torch.cuda.synchronize()
            cold = (time.perf_counter() - t0) * 1000
            result[bs][key] = dict(cold=cold, sweeps=[], batch=[])
            if bs == 32 and key != "plain":
                calls = []
                hooks = [b.register_forward_pre_hook(lambda m, args: calls.append(len(args[0]))) for b in m.blocks]
                parts = [run(x, key) for x in images0.split(500)]
                for hook in hooks:
                    hook.remove()
                c = ev[key][0]
                pred = torch.cat([v[0] for v in parts]).argmax(-1)
                actual = c if key.startswith("F") else torch.cat([v[-1] for v in parts])
                assert sum(calls) == int((6 + 2 * actual).sum())
                result[bs][key].update(
                    route_diff=int((actual != c).sum()),
                    actual_avg=float((pred == load(root / "labels.pt")[-5000:]).float().mean() * 100),
                )
                assert (actual != c).sum() <= 10
                del parts
        for rep in range(5):
            for key in rng.sample(keys, len(keys)):
                v = result[bs][key]
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                for x in batches:
                    run(x, key)
                torch.cuda.synchronize()
                v["sweeps"].append((time.perf_counter() - start) * 1e6 / (bs * n))
                v["MiB"] = torch.cuda.max_memory_allocated() / 2**20
        for key in keys:
            v = result[bs][key]
            for x in batches[: min(32, n)] * (5 if bs == 512 else 1):
                start = time.perf_counter()
                run(x, key)
                torch.cuda.synchronize()
                v["batch"].append((time.perf_counter() - start) * 1000)
            v.update(
                us=statistics.median(v["sweeps"]),
                p50=statistics.median(v["batch"]),
                p95=statistics.quantiles(v["batch"], n=20, method="inclusive")[18],
            )
        (root / "timing.json").write_text(json.dumps(result, indent=2))
        print(name, bs, result[bs]["F4"]["us"], result[bs]["I2.29"]["us"], flush=True)


if __name__ == "__main__":
    main()
