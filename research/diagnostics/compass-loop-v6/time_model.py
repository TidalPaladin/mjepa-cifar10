import json
import statistics
import sys
import time
from pathlib import Path

import mjepa  # noqa: F401
import torch
import yaml
from vit.recurrent import adaptive_inference

from mjepa_cifar10.classification import forward_classifier
from mjepa_cifar10.data import get_val_dataloader


# Run with the frozen study environment and one visible GPU.
# Supply the case name, trusted run directory, and CIFAR-10 training root.
case = sys.argv[1]
d = Path(sys.argv[2])
config = yaml.full_load((d / "config.yaml").read_text())["backbone"]
ck = torch.load(d / "checkpoint.pt", mmap=True, map_location="cpu", weights_only=True)
m = config.instantiate()
m.load_state_dict(ck["teacher"])
m.heads.load_state_dict({k.removeprefix("heads."): t for k, t in ck["backbone"].items() if k.startswith("heads.")})
m.cuda().eval()
batches = [(x.cuda(), y.cuda()) for x, y in get_val_dataloader([32, 32], 512, Path(sys.argv[3]), 0)]
assert sum(y.size(0) for _, y in batches) == 5000


@torch.inference_mode()
def run(x, k, criterion, threshold):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if k:
            feats = m(x, iterations=k)
            counts = torch.full((x.shape[0],), k, device=x.device)
        else:
            feats, counts = adaptive_inference(m, x, threshold=threshold, maximum=4, criterion=criterion)
        return forward_classifier(m, feats).argmax(-1), counts


@torch.inference_mode()
def evaluate(k, criterion=None, threshold=None):
    outputs = [run(x, k, criterion, threshold) for x, y in batches]
    acc = sum(int((p == y).sum()) for (p, _), (_, y) in zip(outputs, batches)) / 5000
    counts = torch.cat([t for _, t in outputs])
    torch.cuda.synchronize()
    times = []
    for i in range(3):
        start = time.perf_counter()
        for x, _ in batches:
            run(x, k, criterion, threshold)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    print(
        json.dumps(
            dict(
                case=case,
                k=k,
                criterion=criterion,
                threshold=threshold,
                acc=acc,
                mean_k=counts.float().mean().item(),
                hist=counts.bincount().tolist(),
                seconds=times,
                us_image=statistics.median(times) * 200,
            )
        ),
        flush=True,
    )


for k in range(1, config.recurrent_iterations + 1):
    evaluate(k)
