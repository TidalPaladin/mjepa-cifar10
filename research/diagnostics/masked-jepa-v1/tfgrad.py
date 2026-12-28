import gc
import json
import sys
from pathlib import Path

import torch
import yaml


sys.path.insert(0, str(Path.cwd()))
from mjepa_cifar10.data import get_train_dataloader
from mjepa_cifar10.masked_diagnostics import prediction_target, target_metrics
from scripts.pretrain import instantiate_jepa


torch.manual_seed(0)
x, y = next(iter(get_train_dataloader([32, 32], 512, Path("/mnt/data/cifar10"), 0, 0, 1, order_seed=0)))
x = x.cuda()


def run(k):
    torch.manual_seed(0)
    cfg = yaml.full_load(Path(f"config/pretrain/masked-jepa-v1-{k}.yaml").read_text())
    m = instantiate_jepa(cfg["backbone"], cfg["jepa"], torch.device("cuda"))
    opt, _ = cfg["optimizer"].instantiate(m, 1740)
    pp = [id(p) for g in opt.param_groups for p in g["params"]]
    assert len(pp) == len(set(pp)) == sum(p.requires_grad for p in m.parameters())
    assert (m.teacher is not None) == (k == "a") and (m.gram_teacher is not None) == (k == "a")
    torch.cuda.reset_peak_memory_stats()
    o = m(x, 2, 0)
    assert prediction_target(m, o).requires_grad == (k == "g")
    losses = m.compute_losses(o, 0, 0)
    pars = [p for n, p in m.student.named_parameters() if not n.startswith("heads.")]
    d, _ = target_metrics(m, o, None)
    for name, term in [
        ("visual", losses.jepa_loss),
        ("global", losses.jepa_loss_cls),
        ("reg", losses.sigreg_loss * losses.sigreg_loss_weight),
    ]:
        gs = torch.autograd.grad(term, pars, allow_unused=True, retain_graph=True)
        d[name] = term.item()
        d[name + "_grad"] = torch.stack([g.float().norm() for g in gs if g is not None]).norm().item()
        del gs
    (losses.reduce() + torch.nn.functional.cross_entropy(o.probes["cls"], y.cuda())).backward()
    assert all(p.grad is not None for p in m.parameters() if p.requires_grad)
    d["memory"] = torch.cuda.max_memory_allocated() / 2**30
    d["parameters"] = sum(p.numel() for p in m.parameters())
    print(json.dumps(dict(case=k, **d), allow_nan=False), flush=True)


for k in sys.argv[1]:
    run(k)
    gc.collect()
    torch.cuda.empty_cache()
