"""Frozen checkpoint preflight. No updates and no writes to the source run."""

import hashlib
import json
from pathlib import Path

import torch
import yaml

from scripts.pretrain import instantiate_jepa, load_checkpoint_metadata, restore_pretraining_checkpoint


ROOT = Path(__file__).resolve().parent
RUN = Path("../../cifar-rotary-study/mjepa-cifar10/logs/research/compass-init-v1/runs/pretrain-d-orthogonal-seed0")
CASES = dict(
    A=(0, 12, 1), AI=(10, 2, 2), AJ=(8, 4, 2), AK=(4, 8, 2), AL=(0, 12, 2), AM=(4, 2, 4), AN=(4, 4, 2), AO=(4, 4, 3)
)
GAINS = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def restore():
    p = RUN / "checkpoint.pt"
    sha = digest(p)
    assert sha == "3691138860c1e49cc241e5592384028f54923581c2e73e41dadd157022597c11"
    config = RUN / "config.yaml"
    assert config.read_bytes() == Path("config/pretrain/vit-small-compass-init-v1-d-orthogonal.yaml").read_bytes()
    cfg = yaml.full_load(config.read_text())
    cfg["jepa"].use_gram_anchoring = False
    cfg["jepa"].gram_start_epoch = None
    m = instantiate_jepa(cfg["backbone"], cfg["jepa"], torch.device("cuda"))
    assert m.gram_teacher is None
    opt, sch = cfg["optimizer"].instantiate(m, 17400)
    restore_pretraining_checkpoint(p, load_checkpoint_metadata(p), m, opt, sch, None)
    ck = torch.load(p, weights_only=True, map_location="cpu", mmap=True)
    assert (ck["epoch"], ck["step"]) == (399, 17400)
    for k, module in [("teacher", m.teacher), ("backbone", m.student), ("predictor", m.predictor)]:
        for name, t in module.state_dict().items():
            assert torch.equal(t.cpu(), ck[k][name])

    def compare(a, b):
        if isinstance(a, dict):
            assert a.keys() == b.keys()
            return sum(compare(v, b[k]) for k, v in a.items())
        if isinstance(a, (list, tuple)):
            return sum(compare(u, v) for u, v in zip(a, b, strict=True))
        if isinstance(a, torch.Tensor):
            assert torch.equal(a.cpu(), b.cpu()) and a.isfinite().all()
            return a.nbytes
        assert a == b, (a, b)
        return 0

    size = compare(ck["optimizer"], opt.state_dict())
    info = dict(
        sha256=sha,
        config_sha256=digest(config),
        optimizer_bytes=size,
        step=ck["step"],
        epoch=ck["epoch"],
        run_id=ck["wandb_run_id"],
        kind=ck["optimizer_kind"],
        gram=False,
    )
    print(info, flush=True)
    (ROOT / "source.json").write_text(json.dumps(info, indent=2))
    return m.eval().requires_grad_(False)


def execute(m, x, case, gain, indices=None):
    start, width, passes = CASES[case]
    end = start + width
    h, _, r = m._prepare_encoder(x, patch_indices=indices)
    h = m._run_blocks(h, r, 0, end, 0)
    for _ in range(1, passes):
        z = m._run_blocks(h, r, start, end, 0)
        h = z if gain == 1 else h + gain * (z - h)
    return m.output_norm(m._run_blocks(h, r, end, 12, 0))


if __name__ == "__main__":
    torch.manual_seed(0)
    model = restore()
    rows = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for grid in (8, 14, 16):
            x = torch.randn(8, 3, 4 * grid, 4 * grid, device="cuda")
            for idx in (None, torch.rand(8, grid * grid, device="cuda").argsort(1)[:, : grid * grid // 2].contiguous()):
                for key, m in (("teacher", model.teacher), ("student", model.student)):
                    ref = m(x, patch_indices=idx)._dense_features
                    for case in list(CASES)[1:]:
                        for gain in GAINS:
                            out = execute(m, x, case, gain, idx)
                            assert out.isfinite().all()
                            if not gain:
                                assert torch.equal(ref, out)
                            rows.append(
                                dict(
                                    grid=grid,
                                    sparse=idx is not None,
                                    branch=key,
                                    case=case,
                                    gain=gain,
                                    max_diff=(ref - out).abs().max().item(),
                                    cosine=torch.nn.functional.cosine_similarity(ref.float(), out.float(), dim=-1)
                                    .mean()
                                    .item(),
                                )
                            )
            print(grid, len(rows), flush=True)
            (ROOT / "parity.json").write_text(json.dumps(rows, indent=2))
