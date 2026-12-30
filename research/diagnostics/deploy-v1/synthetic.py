import torch
import torch.nn.functional as F
from common import base, dataset, ids, load, model, name, root, trace

from mjepa_cifar10.data import MEAN, STD


def generate(x, seed):
    g = torch.Generator().manual_seed(seed)
    n = len(x)

    def rand(k):
        return torch.randint(k, (n,), generator=g)

    # factorial cells shuffled independently in each source split
    cell = torch.arange(n)[torch.randperm(n, generator=g)] % 120
    kind = cell % 5
    width = 2 ** ((cell // 5) % 4)
    band = cell // 20 % 3
    boundary = cell // 60
    # centers are between two pixels for patch boundaries
    cx = rand(6) * 4 + 5.5 + boundary * 2
    cy = rand(6) * 4 + 5.5
    cx = torch.where(boundary.bool(), cx, torch.floor(cx) + rand(2))
    cy = cy.floor() + rand(2)
    vert = rand(2).bool()
    cx, cy = torch.where(vert, cy, cx), torch.where(vert, cx, cy)
    xx, yy = torch.meshgrid(torch.arange(32), torch.arange(32), indexing="xy")
    dx = xx - cx[:, None, None]
    dy = yy - cy[:, None, None]
    w = width[:, None, None].float()

    def gauss(a, b, r):
        return torch.exp(-(a * a + b * b) / (2 * r**2))

    spot = gauss(dx, dy, w / 2.355)
    sep = (w + 2) / 3
    cluster = sum(gauss(dx - a * sep, dy - b * sep, (w / 6).clamp_min(0.45)) for a, b in ((-1, 0), (1, -1), (1, 1)))
    theta = (2 * rand(6) + int(seed == 701))[:, None, None] * torch.pi / 12
    line = torch.exp(-(((dx * theta.cos() + dy * theta.sin()) / 0.65) ** 2)) * (
        (dx * dx + dy * dy) <= (w * 0.75 + 1) ** 2
    )
    texture = torch.randn(dx.shape, generator=g).clamp(-2, 2) * gauss(dx, dy, w / 2)
    cx2 = torch.where(cx < 16, cx + 12, cx - 12)
    cy2 = torch.where(cy < 16, cy + 12, cy - 12)
    multi = spot + gauss(xx - cx2[:, None, None], yy - cy2[:, None, None], w / 2.355)
    m = torch.stack([spot, cluster, line, texture, multi], 1)[torch.arange(n), kind]
    m = m / m.abs().amax((1, 2), keepdim=True).clamp_min(1e-8)
    mean = torch.tensor(MEAN)[None, :, None, None]
    std = torch.tensor(STD)[None, :, None, None]
    orig = x * std + mean
    gray = orig.mean(1, keepdim=True)
    loc = F.avg_pool2d(F.pad(gray, (4, 4, 4, 4), mode="reflect"), 9, 1)
    sq = F.avg_pool2d(F.pad(gray.square(), (4, 4, 4, 4), mode="reflect"), 9, 1)
    contrast = (sq - loc.square()).clamp_min(0).sqrt()[torch.arange(n), 0, cy.long(), cx.long()]
    strength = torch.tensor([0.5, 1.5, 3.0])[band] * contrast.clamp_min(0.04)
    shift = (m * strength[:, None, None])[:, None]
    # Sign chosen to avoid saturation at the center.
    sign = torch.where(gray[torch.arange(n), 0, cy.long(), cx.long()] > 0.5, -1.0, 1.0)
    pos = (orig + shift * sign[:, None, None, None]).clamp(0, 1)
    clean = orig.clamp(0, 1)
    patch = F.max_pool2d(m.abs()[:, None], 4, 4).flatten(1) > 0.25
    assert patch.any(1).all() and ((pos - clean).abs().amax((1, 2, 3)) > 0).all()
    return torch.stack([(clean - mean) / std, (pos - mean) / std]), dict(
        kind=kind,
        width=width,
        band=band,
        boundary=boundary,
        cx=cx,
        cy=cy,
        cx2=cx2,
        cy2=cy2,
        texture=contrast,
        patch=patch,
        signal=m,
        delta=(pos - clean).abs().amax((1, 2, 3)),
    )


@torch.inference_mode()
def main():
    ds = dataset()
    if name == "A":
        for split, ii, seed in [
            ("fit", ids[:10000], 501),
            ("cal", ids[40000:42500], 601),
            ("val", list(ds.indices), 701),
        ]:
            x = torch.stack([ds.dataset[int(i)][0] for i in ii])
            y, info = generate(x, seed)
            print(
                split,
                info["delta"].quantile(torch.tensor([0.01, 0.5, 0.99])),
                info["patch"].float().sum(1).mean(),
                flush=True,
            )
            torch.save((y, info, ii), base / f"{split}.pt")
    m = model()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for split in ("fit", "cal", "val"):
            x, info, ii = load(base / f"{split}.pt", "cpu")
            for j, z in enumerate(x.flatten(0, 1).split(500)):
                f = trace(m, z.cuda())
                assert torch.isfinite(f).all()
                torch.save(f.bfloat16().cpu(), root / f"{split}-{j}.pt")
            print(name, split, flush=True)


if __name__ == "__main__":
    main()
