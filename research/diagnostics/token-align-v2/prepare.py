"""Validate the two Oxford archives and create disjoint downsampled data tensors."""

import hashlib
import io
import re
import tarfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image


root = Path(__file__).resolve().parent / "pets"
for name, digest in [
    ("annotations", "95a8c909bbe2e81eed6a22bccdf3f68f"),
    ("images", "5c4f3ee8e5d25df40f4fd59a7f44e54c"),
]:
    with (root / f"{name}.tar.gz").open("rb") as f:
        assert hashlib.file_digest(f, "md5").hexdigest() == digest
    print("verified", name)
parts = {}
masks = {}
with tarfile.open(root / "annotations.tar.gz", "r|gz") as tar:
    for m in tar:
        if not m.isfile():
            continue
        if m.name in ("annotations/trainval.txt", "annotations/test.txt"):
            parts[Path(m.name).stem] = [
                line.split()[0] for line in tar.extractfile(m).read().decode().splitlines() if line.strip()
            ]
        if re.fullmatch(r"annotations/trimaps/[A-Za-z0-9_]+\.png", m.name):
            masks[Path(m.name).stem] = tar.extractfile(m).read()
assert not set(parts["trainval"]) & set(parts["test"])
names = parts["trainval"] + parts["test"]
print({k: len(v) for k, v in parts.items()})
assert len(names) == len(set(names)) and set(names) <= masks.keys()
lookup = {k: i for i, k in enumerate(names)}
out = {
    g: (
        torch.zeros(len(names), 3, 4 * g, 4 * g, dtype=torch.uint8),
        torch.zeros(len(names), 4 * g, 4 * g, dtype=torch.uint8),
    )
    for g in [14, 16]
}
seen = set()
with tarfile.open(root / "images.tar.gz", "r|gz") as tar:
    for m in tar:
        k = Path(m.name).stem
        if not m.isfile() or k not in lookup or not m.name.endswith(".jpg"):
            continue
        assert k not in seen
        seen.add(k)
        im = Image.open(io.BytesIO(tar.extractfile(m).read())).convert("RGB")
        mask = Image.open(io.BytesIO(masks[k]))
        assert im.size == mask.size
        for g, (images, labels) in out.items():
            size = (g * 4, g * 4)
            images[lookup[k]] = torch.from_numpy(np.array(im.resize(size, Image.Resampling.LANCZOS))).permute(2, 0, 1)
            labels[lookup[k]] = torch.from_numpy(np.array(mask.resize(size, Image.Resampling.NEAREST)))
        if len(seen) % 1000 == 0:
            print(len(seen))
assert seen == set(names)
for g, (x, y) in out.items():
    assert y.min() == 1 and y.max() == 3
    torch.save((x, y, len(parts["trainval"])), root / f"{g}.pt")
    print(g, x.shape, y.bincount() if y.ndim == 1 else y.flatten().bincount())
