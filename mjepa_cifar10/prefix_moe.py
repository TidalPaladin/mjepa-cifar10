"""Opt-in experiment for one routed SwiGLU in the last independent prefix block."""

from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from vit.fused import NormMLP
from vit.initialization import init_linear


def split_project(x: Tensor, sizes: list[int], layers: list[Any]) -> Tensor:
    return torch.cat(
        [
            F.linear(t, layer.weight.to(x.dtype), layer.bias.to(x.dtype))
            for t, layer in zip(x.split(sizes), layers, strict=True)
        ]
    )


class PrefixExperts(nn.Module):
    def __init__(self, base: NormMLP, experts: int, shared: bool = False, depth: int = 4):
        super().__init__()
        self.base = base
        self.shared = shared
        self.count = experts
        self.fast = True
        self.balance: Tensor
        self.loads: Tensor
        w = base.fc1.weight
        width = w.shape[1]
        hidden = base.fc2.in_features // (2 if shared else 1)

        def linear(n: int, m: int, down: bool = False) -> nn.Linear:
            layer = nn.Linear(n, m, device=w.device, dtype=w.dtype)
            init_linear(layer)
            if down:
                with torch.no_grad():
                    layer.weight.mul_((2 * depth) ** -0.5)
            return layer

        if shared:
            base.fc1 = linear(width, 2 * hidden)
            base.fc2 = linear(hidden, width, True)
        self.extra_up = nn.ModuleList()
        self.extra_down = nn.ModuleList()
        for _ in range(experts if shared else experts - 1):
            self.extra_up.append(linear(width, 2 * hidden))
            self.extra_down.append(linear(hidden, width, True))
        self.router = nn.Linear(width, experts, bias=False, device=w.device, dtype=w.dtype)
        init_linear(self.router)

    @property
    def up(self) -> list[Any]:
        return ([] if self.shared else [self.base.fc1]) + list(self.extra_up)

    @property
    def down(self) -> list[Any]:
        return ([] if self.shared else [self.base.fc2]) + list(self.extra_down)

    def metrics(self) -> dict[str, float]:
        assert self.router.weight.grad is not None
        values = {"routing/balance": self.balance.detach(), "routing/router_grad": self.router.weight.grad.norm()}
        for i, (a, b) in enumerate(zip(self.up, self.down, strict=True)):
            values[f"routing/load_{i}"] = self.loads[i]
            values[f"routing/grad_{i}"] = torch.stack([a.weight.grad.norm(), b.weight.grad.norm()]).norm()
        return dict(zip(values, torch.stack(list(values.values())).tolist(), strict=True))

    def forward(self, x: Tensor) -> Tensor:
        z = self.base._normalize_input(x, None, None).flatten(0, 1)
        probs = self.router(z).float().softmax(-1)
        score, route = probs.max(-1)
        counts = route.new_zeros(self.count, dtype=torch.int32).scatter_add_(
            0, route, torch.ones_like(route, dtype=torch.int32)
        )
        if self.training and torch.is_grad_enabled():
            self.loads = counts.float() / route.numel()
            self.balance = self.count * (self.loads * probs.mean(0)).sum()
        order = route.argsort()
        inverse = torch.empty_like(order).scatter_(0, order, torch.arange(order.numel(), device=x.device))
        return self.combine(z, x, score, route, counts, order, inverse)

    def combine(
        self, z: Tensor, x: Tensor, score: Tensor, route: Tensor, counts: Tensor, order: Tensor, inverse: Tensor
    ) -> Tensor:
        y = self.expert_outputs(
            z.index_select(0, order), counts, route.index_select(0, order) if torch.compiler.is_compiling() else None
        ).index_select(0, inverse)
        y = y * (1 + (score - score.detach()))[:, None].to(y.dtype)
        if self.shared:
            u, g = self.base.fc1(z).chunk(2, -1)
            y = y + self.base.fc2(self.base.dropout(u * F.silu(g)))
        return self.base.dropout(y.view_as(x))

    def expert_outputs(self, z: Tensor, counts: Tensor, sorted_ids: Tensor | None) -> Tensor:
        dtype = torch.get_autocast_dtype(z.device.type) if torch.is_autocast_enabled(z.device.type) else z.dtype
        fast = (
            self.fast
            and z.is_cuda
            and dtype == torch.bfloat16
            and z.size(1) % 128 == 0
            and self.base.fc2.in_features % 128 == 0
        )
        sizes = [] if fast or torch.compiler.is_compiling() else counts.tolist()
        ends = counts.cumsum(0, dtype=torch.int32)

        def project(t: Tensor, layers: list[Any]) -> Tensor:
            if fast:
                from .prefix_kernels import project as grouped

                return grouped(
                    t.contiguous(),
                    ends,
                    [layer.weight.to(dtype).contiguous() for layer in layers],
                    [layer.bias.to(dtype).contiguous() for layer in layers],
                )
            if torch.compiler.is_compiling():
                # Portable inference fallback for devices without the BF16 kernels.
                assert sorted_ids is not None
                ids = sorted_ids[:, None]
                result = layers[0](t)
                for i, layer in enumerate(layers[1:], 1):
                    result = torch.where(ids == i, layer(t), result)
                return result
            return split_project(t, sizes, layers)

        def activate(v: Tensor) -> Tensor:
            if fast and self.training and self.base.dropout.p > 0:
                from vit.swiglu_dropout import SwiGLUDropout

                return SwiGLUDropout.apply(v, self.base.dropout.p)
            u, g = v.chunk(2, -1)
            return self.base.dropout(u * F.silu(g))

        hidden = activate(project(z.to(dtype), self.up))
        return project(hidden, self.down)


def install(backbone: Any, experts: int, shared: bool = False) -> None:
    block = backbone.get_block(3)
    device = block.mlp.fc1.weight.device
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        block.mlp = PrefixExperts(block.mlp, experts, shared)
