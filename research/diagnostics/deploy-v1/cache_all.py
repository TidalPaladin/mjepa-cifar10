import hashlib
from pathlib import Path

import torch
from common import dataset, ids, model, name, ref, root, trace


@torch.inference_mode()
def main():
    root.mkdir(parents=True, exist_ok=True)
    m = model()
    ds = dataset()
    assert len(set(ids)) == 45000 and not set(ids) & set(ds.indices)
    (root / "indices.json").write_bytes((ref / "indices.json").read_bytes())
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for j in range(100):
            p = root / f"cache-{j:02}.pt"
            if name == "J" and j < 90:
                if not p.exists():
                    p.symlink_to(ref / p.name)
                continue
            if p.exists():
                continue
            ii = (ids + list(ds.indices))[500 * j : 500 * (j + 1)]
            x = torch.stack([ds.dataset[int(i)][0] for i in ii]).cuda()
            z = trace(m, x)
            if j in (0, 90):
                f = m(x)
                torch.testing.assert_close(z[-1], torch.cat([f.cls_tokens, f.visual_tokens], 1))
                print(name, j, z.shape, flush=True)
            assert z.isfinite().all()
            torch.save(z.bfloat16().cpu(), p)
            if j >= 90:
                torch.save(trace(m, x.flip(-1)).bfloat16().cpu(), root / f"flip-{j}.pt")
            if j % 20 == 0:
                print(j, flush=True)
    if name == "J":
        for f in ("weights.pt", "thresholds.json"):
            if not (root / f).exists():
                (root / f).symlink_to(ref / f)
    else:
        src = (
            Path("research/diagnostics/j-label-free-exits-v1/train.py")
            .read_text()
            .replace("/mnt/data/j-label-free-exits-v1", str(root))
            .replace('in "BCDEFGHI"', 'in "I"')
        )
        with torch.inference_mode(False):
            exec(compile(src, "train.py", "exec"), {})
    (root / "locked.sha256").write_text(
        "\n".join(
            hashlib.sha256((root / f).read_bytes()).hexdigest() + "  " + f
            for f in ["weights.pt", "thresholds.json", "indices.json"]
        )
    )


if __name__ == "__main__":
    main()
