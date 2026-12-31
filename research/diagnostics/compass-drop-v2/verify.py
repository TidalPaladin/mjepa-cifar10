import gc
import json
import sys
from pathlib import Path

import torch
import yaml


sys.path.insert(0, str(Path.cwd()))
from mjepa_cifar10.refinement import prepare, set_gain
from scripts.pretrain import instantiate_jepa, load_checkpoint_metadata, restore_pretraining_checkpoint


def tensors(obj):
    if torch.is_tensor(obj):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from tensors(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from tensors(v)


def verify(d):
    t = json.loads((d / "terminal.json").read_text())
    assert t["exit_code"] == 0
    cfg = yaml.full_load((d / "config.yaml").read_text())
    m = instantiate_jepa(cfg["backbone"], cfg["jepa"], torch.device("cuda"), structured_depth=True)
    steps = cfg["trainer"].num_epochs * 87 // 2
    if "structured_scratch" in cfg:
        m.student.configure(cfg["structured_scratch"])
        opt, sch = cfg["optimizer"].instantiate(m, total_steps=steps)
    else:
        opt, sch = prepare(m, cfg["optimizer"], steps, cfg["refinement"]["case"], resume=True)
    assert m.student.case == "g" and m.teacher.case == "a"
    p = d / "checkpoint.pt"
    ck = torch.load(p, weights_only=True, map_location="cpu", mmap=True)
    assert all(torch.isfinite(v).all() for v in tensors(ck))
    restore_pretraining_checkpoint(p, load_checkpoint_metadata(p), m, opt, sch, t["wandb_run_id"])
    assert ck["epoch"] == cfg["trainer"].num_epochs - 1 and ck["step"] == steps
    assert ck["teacher"] is not None and not m.align_exits
    for name, part in [("backbone", m.student), ("predictor", m.predictor), ("teacher", m.teacher)]:
        if part is not None:
            assert all(torch.equal(v.cpu(), ck[name][k]) for k, v in part.state_dict().items())
    assert ("gram_teacher" in ck) == (m.gram_teacher is not None)
    if m.gram_teacher is not None:
        assert all(torch.equal(v.cpu(), ck["gram_teacher"][k]) for k, v in m.gram_teacher.state_dict().items())
    set_gain(m, ck["epoch"])
    assert all(s.last_epoch == steps for s in sch.schedulers.values())
    assert "gram_teacher" not in ck
    m.eval()
    x = torch.randn(4, 3, 32, 32, device="cuda")
    with torch.no_grad():
        torch.manual_seed(4)
        a = m(x, 2, ck["epoch"])
        torch.manual_seed(4)
        b = m(x, 2, ck["epoch"])
        torch.testing.assert_close(a.pred, b.pred, atol=0, rtol=0)
    metrics = dict(
        steps=steps,
        optimizer_bytes=sum(v.nbytes for v in tensors(ck["optimizer"])),
        model_bytes=sum(p.nbytes for p in m.parameters()),
        teacher_bytes=sum(p.nbytes for p in m.teacher.parameters()) if m.teacher else 0,
        gram_bytes=sum(p.nbytes for p in m.gram_teacher.parameters()) if m.gram_teacher else 0,
    )
    print(d.name, metrics, flush=True)
    (d / "restore-check.json").write_text(json.dumps(metrics))


for d in sorted((Path("logs/research") / sys.argv[1] / "runs").glob("pretrain-*")):
    if (d / "terminal.json").exists() and (not sys.argv[2:] or d.name.split("-")[1] in sys.argv[2:]):
        verify(d)
        gc.collect()
