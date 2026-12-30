"""Pretrained CIFAR A recurrent conversion. The original blocks retain their physical depth."""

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

from .structured_depth import StructuredJ


J_SOURCE = (
    Path(__file__).resolve().parents[1] / "logs/research/compass-loop-v3/runs/pretrain-j-norms-seed0/checkpoint.pt"
)
J_SHA = "56ed08a67acf73c85281c92c26903ecf702b72becefe0662400f395e2240b75a"
SOURCE = (
    Path(__file__).resolve().parents[3]
    / "cifar-rotary-study/mjepa-cifar10/logs/research/compass-init-v1/runs/pretrain-d-orthogonal-seed0/checkpoint.pt"
)
SHA = "3691138860c1e49cc241e5592384028f54923581c2e73e41dadd157022597c11"
CASES = {"p0", "p1", "p2", "p3", "p4", "p5", "p6", "r0", "r2", "r3", "r4"}


class RefineA(ViT):
    case = ""
    gain = 1.0
    start = 4
    passes = 1

    def convert(self, case: str) -> None:
        if case not in CASES or self.case or self.config.depth != 12 or self.config.recurrent_blocks:
            raise ValueError("Expected one conversion from conventional A")
        self.case = case
        self.start = 8 if case == "r2" else 4
        self.passes = 1 if case in {"p0", "r0"} else 3 if case == "r4" else 2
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
            for visit in range(1, self.passes):
                for i in range(self.start, self.start + 4):
                    prefix = self.slot(i, visit)
                    for key, p in self.blocks[i].named_parameters():
                        if ("norm" in key and case != "p2") or (key.startswith("layer_scale_") and case != "p1"):
                            self.extra[prefix + key.replace(".", "__")] = nn.Parameter(p.detach().clone())

    @staticmethod
    def slot(i: int, visit: int) -> str:
        # Preserve original R3 checkpoint keys for the first repeat.
        return f"b{i}__" if visit == 1 else f"repeat{visit}_b{i}__"

    def modulation(self, i: int, branch: str, term: str) -> Tensor:
        v = self.extra[f"b{i}_{branch}_{term}"]
        if self.case == "p5":
            return v
        # Absolute iteration 2, two Fourier frequencies. No requested-budget input.
        a, b, c, d = v.chunk(4)
        return (math.sin(2) * a + math.cos(2) * b + math.sin(0.2) * c + math.cos(0.2) * d) / math.sqrt(2)

    def overrides(self, i: int, visit: int) -> dict[str, Tensor]:
        prefix = self.slot(i, visit)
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
        n = self.passes if iterations is None else iterations
        if type(n) is not int or not 1 <= n <= self.passes or not 0 <= last_iteration_gain <= 1:
            raise ValueError("Unsupported refinement budget")
        h, size, r = self._prepare_encoder(x, mask, rope_seed, conditioning, patch_indices=patch_indices)
        end = self.start + 4
        h = self._run_blocks(h, r, 0, end, 0, conditioning)

        def finish(v: Tensor) -> ViTFeatures:
            v = self._run_blocks(v, r, end, 12, 0, conditioning)
            return ViTFeatures(
                self.output_norm(v) if output_norm else v,
                self.config.num_register_tokens,
                self.config.num_cls_tokens,
                size,
            )

        exits: tuple[ViTFeatures, ...] = ()
        # The conversion ramp applies once to each extra whole pass, never to the suffix.
        g = self.gain * last_iteration_gain
        for visit in range(1, n):
            if collect_all:
                exits = (*exits, finish(h))
            z = h + self.extra["time"] if self.case == "p4" else h
            for i in range(self.start, end):
                z = torch.func.functional_call(self.blocks[i], self.overrides(i, visit), (z, r[i], conditioning))
            h = z if g == 1.0 else h + g * (z - h)
        return (*exits, finish(h))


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
        or not isinstance(m.student, (RefineA, StructuredJ))
    ):
        raise ValueError("Refinement requires A or J with EMA, NorMuon and no Gram")
    path, digest = (J_SOURCE, J_SHA) if isinstance(m.student, StructuredJ) else (SOURCE, SHA)
    source = None
    if not resume:
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError("Unexpected source checkpoint")
        source, old_schedule = config.instantiate(m, 17400)
        step, epoch = load_checkpoint(path, m.student, m.predictor, m.teacher, source, old_schedule)
        if (step, epoch) != (17400, 399):
            raise ValueError("Unexpected source horizon")
    if case.startswith("p"):
        for name, p in m.student.named_parameters():
            p.requires_grad_(name.startswith("heads.") or (case == "p0" and ("norm" in name or "layer_scale_" in name)))
    if isinstance(m.student, StructuredJ):
        m.student.configure(case)
        m.student.step_offset = 17400
    else:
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
