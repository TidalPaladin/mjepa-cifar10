"""CIFAR routing trials. Routes live only within one encoder execution."""

import math
from typing import Any

import torch
from torch import Tensor
from vit import ViT, ViTConfig, ViTFeatures
from vit.transformer import _merge_branch, _sample_rows, _split_branch

from .prefix_moe import PrefixExperts


class ExpertChoice(PrefixExperts):
    multiplicity: Tensor
    batch_choice = False

    def select(self, prob: Tensor) -> tuple[Tensor, Tensor]:
        b, n, e = prob.shape
        if n % e:
            raise ValueError("The per-image assignment budget must be divisible by expert count")
        if self.batch_choice:
            prob = prob.reshape(1, b * n, e)
        score, idx = prob.transpose(1, 2).topk(prob.size(1) // e, dim=-1, sorted=False)
        idx = idx + torch.arange(prob.size(0), device=idx.device)[:, None, None] * prob.size(1)
        return score.transpose(0, 1).flatten(), idx.transpose(0, 1).flatten()

    def forward(self, x: Tensor) -> Tensor:
        z = self.base._normalize_input(x, None, None)
        prob = self.router(z).float().softmax(-1)
        score, idx = self.select(prob)
        flat = z.flatten(0, 1)
        counts = idx.new_full((self.count,), idx.numel() // self.count, dtype=torch.int32)
        ids = (
            torch.arange(self.count, device=x.device).repeat_interleave(idx.numel() // self.count)
            if torch.compiler.is_compiling()
            else None
        )
        y = self.expert_outputs(flat.index_select(0, idx), counts, ids)
        y = y * (1 + (score - score.detach()))[:, None].to(y.dtype)
        mult = idx.new_zeros(idx.numel(), dtype=torch.float32).scatter_add_(0, idx, torch.ones_like(score))
        if self.training and torch.is_grad_enabled():
            self.loads = counts.float() / idx.numel()
            self.balance = z.new_zeros(())
            self.multiplicity = mult.view(x.shape[:2])
        out = flat.new_zeros(flat.shape, dtype=torch.float32).index_add_(0, idx, y.float())
        return self.base.dropout((out / mult.clamp_min(1)[:, None]).to(y.dtype).view_as(x))

    def metrics(self) -> dict[str, float]:
        values = super().metrics()
        for name, t in [
            ("all", self.multiplicity),
            ("global", self.multiplicity[:, :8]),
            ("visual", self.multiplicity[:, 8:]),
        ]:
            values[f"routing/{name}_miss"] = (t == 0).float().mean().item()
            values[f"routing/{name}_multiple"] = (t > 1).float().mean().item()
        return values


def install_choice(backbone: Any, placement: str = "choice") -> None:
    """Keep the prefix default. In the matched J trials both new sites are physical block six."""
    pos = 3
    if placement != "choice":
        c = backbone.config
        if placement not in ("core", "suffix") or (
            c.depth,
            c.recurrent_blocks,
            c.recurrent_iterations,
            c.recurrent_suffix_blocks,
            c.separate_iteration_norms,
        ) != (6, 2, 4, int(placement == "suffix"), True):
            raise ValueError("Expert placement requires a matching six-block schedule")
        pos = 5
    block = backbone.get_block(pos)
    device = block.mlp.fc1.weight.device
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        block.mlp = ExpertChoice(block.mlp, 4, depth=pos + 1)
    if placement == "core":
        # functional_call requires the paths under the wrapped MLP for F on visits 2–4.
        for slot in range(1, len(backbone.iteration_params), 2):
            group = backbone.iteration_params[slot]
            backbone.iteration_params[slot] = torch.nn.ParameterDict(
                {
                    key.replace("mlp__", "mlp__base__", 1) if key.startswith("mlp__") else key: value
                    for key, value in group.items()
                }
            )


class ReuseBank(PrefixExperts):
    def choose(self, z: Tensor) -> tuple[Tensor, Tensor]:
        p = self.router(z).float().softmax(-1)
        score, route = p.max(-1)
        if self.training and torch.is_grad_enabled():
            self.loads = self.counts(route.flatten()).float() / route.numel()
            self.balance = self.count * (self.loads * p.mean((0, 1))).sum()
        return score, route

    def counts(self, r: Tensor) -> Tensor:
        return r.new_zeros(self.count, dtype=torch.int32).scatter_add_(0, r, torch.ones_like(r, dtype=torch.int32))

    def layout(self, r: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        order = r.argsort()
        inverse = torch.empty_like(order).scatter_(0, order, torch.arange(r.numel(), device=r.device))
        return self.counts(r), order, inverse


class ReuseViT(ViT):
    reuse = True

    def __init__(self, config: ViTConfig, device: torch.device | None = None):
        super().__init__(config, device=device)
        if (
            (config.depth, config.recurrent_blocks, config.recurrent_iterations) != (6, 2, 4)
            or config.separate_iteration_norms
            or config.recurrent_suffix_blocks
            or config.residual_init != "depth_scaled"
        ):
            raise ValueError("Expected D with two recurrent blocks")
        with torch.random.fork_rng(devices=[device] if device is not None and device.type == "cuda" else []):
            for pos in (4, 5):
                b: Any = self.get_block(pos)
                b.mlp = ReuseBank(b.mlp, 5, depth=pos + 1)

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
        loops = 4 if iterations is None else iterations
        if not 1 <= loops <= 4 or conditioning is not None or last_iteration_gain != 1.0:
            raise ValueError("Only unconditioned visits 1 to 4 are supported")
        x, size, rot = self._prepare_encoder(x, mask, rope_seed, patch_indices=patch_indices)
        x = self._run_blocks(x, rot, 0, 4, 0)
        routes = {}
        layouts = {}
        outputs = []
        for visit in range(loops):
            for pos in (4, 5):
                b: Any = self.get_block(pos)
                bank: ReuseBank = b.mlp
                gain = math.sqrt((pos + 1) / (pos + 1 + 2 * visit))
                x = b._attention_residual(x, rot[pos], gain)
                ids = _sample_rows(x, b.drop_path_rate, self.training)
                shortcut, selected, inv = _split_branch(x, ids)
                # Decide before dropping rows. Later visits can keep a different subset.
                if not visit or not self.reuse:
                    all_z = bank.base._normalize_input(x, None, None)
                    routes[pos] = bank.choose(all_z)
                    z = all_z if ids is None else all_z.index_select(0, ids)
                else:
                    z = bank.base._normalize_input(selected, None, None)
                score, route = routes[pos]
                if ids is not None:
                    score = score.index_select(0, ids)
                    route = route.index_select(0, ids)
                r = route.flatten()
                if ids is not None or not visit or not self.reuse:
                    layouts[pos] = bank.layout(r)
                y = bank.combine(z.flatten(0, 1), selected, score.flatten(), r, *layouts[pos])
                x = _merge_branch(shortcut, y * gain, ids, inv, b.layer_scale_mlp)
            if collect_all or visit == loops - 1:
                outputs.append(
                    ViTFeatures(
                        self.output_norm(x) if output_norm else x,
                        self.config.num_register_tokens,
                        self.config.num_cls_tokens,
                        size,
                    )
                )
        return tuple(outputs)
