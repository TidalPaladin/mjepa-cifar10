"""Pretrained CIFAR A to AN conversion. The original blocks retain their physical depth."""

import hashlib
import math
from pathlib import Path
from typing import Any, cast

import torch
from mjepa.optimizer import CompositeOptimizer, CompositeScheduler, OptimizerConfig
from mjepa.trainer import load_checkpoint
from torch import Tensor, nn
from torch.optim.lr_scheduler import LambdaLR
from vit import ViT, ViTFeatures


SOURCE = (
    Path(__file__).resolve().parents[3]
    / "cifar-rotary-study/mjepa-cifar10/logs/research/compass-init-v1/runs/pretrain-d-orthogonal-seed0/checkpoint.pt"
)
SHA = "3691138860c1e49cc241e5592384028f54923581c2e73e41dadd157022597c11"
CASES = {"p0", "p1", "p2", "p3", "p4", "p5", "p6", "r0", "r3"}


class RefineA(ViT):
    case = ""
    gain = 1.0

    def convert(self, case: str) -> None:
        if case not in CASES or self.case or self.config.depth != 12 or self.config.recurrent_blocks:
            raise ValueError("Expected one conversion from conventional A")
        self.case = case
        self.extra = nn.ParameterDict()
        template = next(self.blocks[4].parameters())
        width = self.config.hidden_size
        if case == "p4":
            self.extra["time"] = nn.Parameter(template.new_zeros(width))
        elif case in {"p5", "p6"}:
            for i in range(4, 8):
                for branch in ("attn", "mlp"):
                    for term in ("scale", "bias", "gate"):
                        self.extra[f"b{i}_{branch}_{term}"] = nn.Parameter(
                            template.new_zeros(width * (4 if case == "p6" else 1))
                        )
        elif case not in {"r0", "p0"}:
            for i in range(4, 8):
                for key, p in self.blocks[i].named_parameters():
                    if ("norm" in key and case != "p2") or (key.startswith("layer_scale_") and case != "p1"):
                        self.extra[f"b{i}__" + key.replace(".", "__")] = nn.Parameter(p.detach().clone())

    def modulation(self, i: int, branch: str, term: str) -> Tensor:
        v = self.extra[f"b{i}_{branch}_{term}"]
        if self.case == "p5":
            return v
        # Absolute iteration 2, two Fourier frequencies. No requested-budget input.
        a, b, c, d = v.chunk(4)
        return (math.sin(2) * a + math.cos(2) * b + math.sin(0.2) * c + math.cos(0.2) * d) / math.sqrt(2)

    def overrides(self, i: int) -> dict[str, Tensor]:
        prefix = f"b{i}__"
        if self.case not in {"p5", "p6"}:
            return {n[len(prefix) :].replace("__", "."): v for n, v in self.extra.items() if n.startswith(prefix)}
        params = dict(self.blocks[i].named_parameters())
        out = {}
        for branch, sub in (("attn", "self_attention"), ("mlp", "mlp")):
            scale = 1 + self.modulation(i, branch, "scale")
            shift = self.modulation(i, branch, "bias")
            gate = self.modulation(i, branch, "gate") + (0 if self.case == "p5" else 1)
            for stream in ("", "visual_"):
                stem = f"{sub}.{stream}norm."
                out[stem + "weight"] = params[stem + "weight"] * scale
                out[stem + "bias"] = params[stem + "bias"] * scale + shift
                key = f"layer_scale_{branch}.{stream}gamma"
                out[key] = params[key] * gate
        return out

    def forward_iterations(
        self,
        x: Tensor,
        mask: Tensor | None = None,
        rope_seed: int | None = None,
        *,
        iterations: int | None = None,
        last_iteration_gain: float = 1.0,
        collect_all: bool = True,
        output_norm: bool = True,
        conditioning: Tensor | None = None,
        patch_indices: Tensor | None = None,
    ) -> tuple[ViTFeatures, ...]:
        extended = self.case not in {"", "p0", "r0"}
        n = iterations if iterations is not None else (2 if extended else 1)
        if n not in (1, 2) or (n == 2 and not extended) or not 0 <= last_iteration_gain <= 1:
            raise ValueError("Unsupported refinement budget")
        h, size, r = self._prepare_encoder(x, mask, rope_seed, conditioning, patch_indices=patch_indices)
        h = self._run_blocks(h, r, 0, 8, 0, conditioning)

        def finish(v: Tensor) -> ViTFeatures:
            v = self._run_blocks(v, r, 8, 12, 0, conditioning)
            return ViTFeatures(
                self.output_norm(v) if output_norm else v,
                self.config.num_register_tokens,
                self.config.num_cls_tokens,
                size,
            )

        if n == 1:
            return (finish(h),)
        exits = (finish(h),) if collect_all else ()
        z = h + self.extra["time"] if self.case == "p4" else h
        for i in range(4, 8):
            z = torch.func.functional_call(self.blocks[i], self.overrides(i), (z, r[i], conditioning))
        g = self.gain * last_iteration_gain
        return (*exits, finish(z if g == 1.0 else h + g * (z - h)))


def set_gain(m: Any, epoch: int) -> None:
    if isinstance(m.student, RefineA):
        m.student.gain = m.teacher.gain = 1.0 if m.student.case == "p5" else min(1.0, (epoch + 1) / 10)


def prepare(
    m: Any, config: OptimizerConfig, steps: int, case: str, *, resume: bool = False
) -> tuple[CompositeOptimizer, CompositeScheduler]:
    if (
        m.gram_teacher is not None
        or m.teacher is None
        or config.kind != "hybrid_normuon"
        or not isinstance(m.student, RefineA)
    ):
        raise ValueError("Refinement requires A with EMA, NorMuon and no Gram")
    source = None
    if not resume:
        with SOURCE.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
                raise ValueError("Unexpected source A")
        source, old_schedule = config.instantiate(m, 17400)
        step, epoch = load_checkpoint(SOURCE, m.student, m.predictor, m.teacher, source, old_schedule)
        if (step, epoch) != (17400, 399):
            raise ValueError("Unexpected source horizon")
    if case.startswith("p"):
        for name, p in m.student.named_parameters():
            p.requires_grad_(name.startswith("heads.") or (case == "p0" and ("norm" in name or "layer_scale_" in name)))
    m.student.convert(case)
    m.teacher.convert(case)
    m.teacher.requires_grad_(False)
    opt, _ = config.instantiate(m, steps)
    assert isinstance(opt, CompositeOptimizer)
    schedules = {}
    warm = max(1, int(0.05 * steps))

    def multiplier(t: int) -> float:
        if t <= warm:
            return 0.1 + 0.9 * t / warm
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (t - warm) / max(steps - warm, 1)))

    seen = set()
    for key, part in opt.optimizers.items():
        for group in part.param_groups:
            for p in group["params"]:
                if id(p) in seen:
                    raise ValueError("Duplicate parameter")
                seen.add(id(p))
                if isinstance(source, CompositeOptimizer):
                    old = source.optimizers[key].state
                    if p in old:
                        part.state[p] = old[p]
        schedules[key] = LambdaLR(part, multiplier)
    if seen != {id(p) for p in m.parameters() if p.requires_grad}:
        raise ValueError("Optimizer coverage mismatch")
    return opt, CompositeScheduler(cast(Any, schedules), config.kind)
