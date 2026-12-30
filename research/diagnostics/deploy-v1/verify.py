"""Validate the retained split, policy locks, feature lineage, evidence and matched controls."""

import csv
import hashlib
import json
from pathlib import Path

import torch


d = Path("/mnt/data/deploy-v1")


def read(p):
    return torch.load(p, weights_only=True, map_location="cpu")


def hash_file(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    parts = []
    manifest = {}
    for s in ["fit", "cal", "val"]:
        views, m, ii = read(d / f"{s}.pt")
        parts.append(set(ii))
        assert len(ii) == len(set(ii)) and m["patch"].shape == (len(ii), 64)
        assert m["patch"].any(1).all() and torch.isfinite(views).all()
        assert m["delta"].min() > 0
        manifest[s] = dict(
            count=len(ii),
            sha=hash_file(d / f"{s}.pt"),
            bins=(m["kind"] + 5 * m["band"] + 15 * m["boundary"]).bincount().tolist(),
        )
    assert sum(map(len, parts)) == len(set.union(*parts))
    for n in "AJT":
        root = d / n
        for line in (root / "locked.sha256").read_text().splitlines():
            h, f = line.split()
            assert hash_file(root / f) == h
        ids = json.loads((root / "indices.json").read_text())
        assert parts[0] <= set(ids[:40000]) and parts[1] <= set(ids[40000:]) and not parts[2].intersection(ids)
        assert len(ids) == len(set(ids)) == 45000
        assert torch.equal(read(root / "labels.pt"), read(d / "J/labels.pt"))
        assert (read(root / "labels.pt")[-5000:].bincount() == 500).all()
        ev = read(root / "evidence.pt")
        probes = json.loads((root / "probe.json").read_text())
        assert len(ev) == 18
        for k, (c, hit) in ev.items():
            assert c.shape == (5000,) and hit.shape == (3, 5000)
            assert c.min() >= 0 and c.max() <= 3
            assert abs(float(hit[2].float().mean() * 100) - probes[k]["avg"]) < 0.001
        if n != "T":
            effects = read(root / "effects.pt")
            for key, v in effects.items():
                assert len(v[0]) == 5000 and v[2].isfinite().all()
            for h in range(6):
                state, logits = read(root / f"global{h}.pt")
                assert logits.shape == (4, 5000, 10) and logits.isfinite().all()
                assert len(state["w"]) == (4 if h == 0 else 1)
            rows = list(csv.DictReader((root / "signals.csv").open()))
            assert float(next(r for r in rows if r["head"] == "position" and r["group"] == "all")["auroc"]) == 50
        manifest[n] = {
            f: hash_file(root / f)
            for f in ["indices.json", "weights.pt", "heads.pt", "gate.json", "evidence.pt", "labels.pt"]
        }
    (d / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("Verified 3 encoders, 54 exit policies, 2 sets of shared heads and disjoint synthetic source splits.")


if __name__ == "__main__":
    main()
