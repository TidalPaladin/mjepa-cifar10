"""Training-only row selection for four visits to J's two-block core."""

import math

import torch
from torch import Tensor
from vit import ViT, ViTFeatures
from vit.rope import IndexedRotations
from vit.transformer import TransformerEncoderLayer, _subset_batch, _subset_batched_rope


def selections(case: str, n: int, device: torch.device) -> list[Tensor | None]:
    def draw(p: float) -> Tensor:
        return torch.randperm(n, device=device)[: max(1, round(p * n))]

    if case in ("b", "c"):
        return [draw(0.9) for _ in range(8 if case == "b" else 4)]
    if case == "g":
        # Split F's budget equally between truncated prefixes and middle skips.
        order = draw(1.0)
        unit = round(n / 57)
        last = order[3 * unit :]

        def middle(k: int) -> Tensor:
            keep = max(1, len(last) - round(n / 19))
            active = last[torch.randperm(len(last), device=device)[:keep]]
            return torch.cat((order[k * unit : 3 * unit], active))

        return [None, middle(1), middle(2), last]
    if case == "e":
        order = draw(1.0)
        return [None] + [order[: max(1, round(n * k / 15))] for k in (14, 13, 12)]
    if case not in ("d", "f"):
        raise ValueError(case)
    keep = 0.8 if case == "d" else 2 * 0.9 / 0.95 - 1
    return [None, draw(keep), draw(keep), None]


def merge(x: Tensor, idx: Tensor, y: Tensor, scaled: bool) -> Tensor:
    if scaled:
        z = x.index_select(0, idx)
        y = z + (y - z) * (len(x) / len(idx))
    return x.index_copy(0, idx, y)


class StructuredJ(ViT):
    case = "a"
    step_offset = 0

    def configure(self, case: str) -> None:
        c = self.config
        if (
            case not in tuple("abcdefg")
            or (c.depth, c.recurrent_blocks, c.recurrent_iterations) != (6, 2, 4)
            or not c.separate_iteration_norms
            or c.residual_init != "depth_scaled"
            or c.recurrent_suffix_blocks
            or c.inject_visual
            or c.staged_core
            or c.qv_rank
        ):
            raise ValueError("Requires J with four visits and separate norms")
        self.case = case
        for block in self.blocks[4:]:
            assert isinstance(block, TransformerEncoderLayer)
            block.drop_path_rate = {"a": 0.1, "f": 0.05, "g": 0.05}.get(case, 0.0)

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
        if not self.training or self.case == "a":
            return super().forward_iterations(
                x,
                mask,
                rope_seed,
                iterations=iterations,
                last_iteration_gain=last_iteration_gain,
                collect_all=collect_all,
                output_norm=output_norm,
                conditioning=conditioning,
                patch_indices=patch_indices,
            )
        if iterations not in (None, 4) or last_iteration_gain != 1 or conditioning is not None:
            raise ValueError("Only unconditioned full-schedule training is supported")
        x, size, r = self._prepare_encoder(x, mask, rope_seed, None, patch_indices=patch_indices)
        x = self._run_blocks(x, r, 0, 4, 0)
        per_block = self.case == "b"
        rows = iter(selections(self.case, len(x), x.device))
        outputs = []
        for visit in range(4):
            for start in (4, 5) if per_block else (4,):
                idx = next(rows)
                h = x if idx is None else x.index_select(0, idx)
                for j in range(start, start + 1 if per_block else 6):
                    rope = r[j]
                    if isinstance(rope, IndexedRotations):
                        rope = IndexedRotations(rope.grid, _subset_batch(rope.indices, idx, len(x)), rope.fuse_qk)
                    else:
                        rope = _subset_batched_rope(rope, idx, len(x))
                    block = self.blocks[j]
                    if visit:
                        slot = (visit - 1) * 2 + j - 4
                        params: dict[str, Tensor] = {
                            k.replace("__", "."): v for k, v in self.iteration_params[slot].named_parameters()
                        }
                        gain = math.sqrt((j + 1) / (j + 1 + 2 * visit))
                        h = torch.func.functional_call(block, params, (h, rope, None, gain))
                    else:
                        h = block(h, rope)
                x = h if idx is None else merge(x, idx, h, per_block)
            if collect_all or visit == 3:
                outputs.append(
                    ViTFeatures(
                        self.output_norm(x) if output_norm else x,
                        self.config.num_register_tokens,
                        self.config.num_cls_tokens,
                        size,
                    )
                )
        return tuple(outputs)
