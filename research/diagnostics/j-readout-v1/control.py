"""Post-hoc linear-probe control for access to the patch mean, after locking all routes."""

import json

import torch
from cache import dataset
from readout import pooled, root, shard, source
from results import get
from torch.nn import functional as F


@torch.inference_mode()
def main():
    val = dataset()
    ids = json.loads((source / "indices.json").read_text())
    split = torch.load("/mnt/data/j-exits/probes/heads.pt", map_location="cpu", weights_only=True)["fit"]
    order = {idx: i for i, idx in enumerate(ids)}
    train = [order[j] for j in split]
    y = torch.tensor(val.dataset.targets, device="cuda")[split]
    data = torch.cat([torch.stack([pooled(z.float()) for z in shard(j)]) for j in range(90)], 1)
    x = get("val0.pt")
    labels = get("validation-targets.pt")
    counts = get("counts.pt")
    results = {}
    for name, start in [("mean", 384), ("concat", 0)]:
        predictions = []
        for i in range(4):
            a = data[i, train, start:].double()
            mu = a.mean(0)
            a -= mu
            cov = a.T @ a / len(a)
            w = torch.linalg.solve(
                cov + 0.01 * cov.diag().mean() * torch.eye(len(cov), device="cuda"),
                a.T @ F.one_hot(y, 10).double() / len(a),
            )
            predictions.append(((pooled(x[i])[:, start:].double() - mu) @ w).argmax(1) == labels)
        correct = torch.stack(predictions)
        results[name] = [round(float(a.float().mean()) * 100, 2) for a in correct]
        for k in ["I2.29", "S2.29"]:
            results[name + k] = round(
                float(correct[counts[k] - 1, torch.arange(len(labels), device="cuda")].float().mean()) * 100, 2
            )
        if name == "concat":
            hit = {
                k: correct[counts[k] - 1, torch.arange(len(labels), device="cuda")].float() * 100
                for k in ("I2.29", "S2.29")
            }
            hit["full"] = correct[-1].float() * 100
            hit["pooled"] = get("paired.pt")["I2.29-P"]["probe"]
            torch.save({k: v.cpu() for k, v in hit.items()}, root / "control-paired.pt")
            for k in ("S2.29", "full", "pooled"):
                diff = hit["I2.29"] - hit[k]
                results["paired_vs_" + k] = [diff.mean().item(), 1.96 * diff.std().item() / len(diff) ** 0.5]
    print(results)
    (root / "control.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
