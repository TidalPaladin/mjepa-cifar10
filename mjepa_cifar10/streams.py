"""Fixed token-type specialization for the looped J research encoder."""

from copy import deepcopy
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from vit.attention import project_token_specialized_qkv_packed


class StreamMLP(nn.Module):
    def __init__(self, base: Any):
        super().__init__()
        self.n = base.num_global_tokens
        self.global_mlp = base
        self.visual_mlp = deepcopy(base)
        self.visual_mlp.norm = base.visual_norm
        for part in (base, self.visual_mlp):
            part.visual_norm = None
            part.num_global_tokens = 0

    def forward(self, x: Tensor) -> Tensor:
        return torch.cat((self.global_mlp(x[:, : self.n]), self.visual_mlp(x[:, self.n :])), dim=1)


def _joint(a: Any, visual_out: nn.Linear, x: Tensor, attn_mask: Tensor | None, rope: Any) -> Tensor:
    n = a.num_global_tokens
    q, k, v = project_token_specialized_qkv_packed(
        x,
        n,
        a.qkv_proj.weight,
        a.qkv_proj.bias,
        a.visual_qkv_proj.weight,
        a.visual_qkv_proj.bias,
        a.norm.weight,
        a.norm.bias,
        a.visual_norm.weight,
        a.visual_norm.bias,
        a._use_layer_norm,
        a._head_dim,
        a.norm.eps,
        a.q_norm.weight,
        a.q_norm.bias,
        a.k_norm.weight,
        a.k_norm.bias,
        a._use_layer_norm,
        a.q_norm.eps,
        a._qk_normalization,
        rope,
    )
    y = (
        F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=a.attention_dropout.p if a.training else 0.0, enable_gqa=True
        )
        .transpose(1, 2)
        .flatten(2)
    )
    return a.dropout(torch.cat((a.out_proj(y[:, :n]), visual_out(y[:, n:])), dim=1))


_compiled_joint = torch.compile(_joint, fullgraph=True)


class StreamAttention(nn.Module):
    def __init__(self, base: Any):
        super().__init__()
        self.base = base
        if base.visual_qkv_proj is None:
            base.visual_qkv_proj = deepcopy(base.qkv_proj)
        self.visual_out = deepcopy(base.out_proj)

    def forward(self, x: Tensor, attn_mask: Tensor | None = None, rope: Any = None) -> Tensor:
        fn = _compiled_joint if x.is_cuda and not torch.compiler.is_compiling() else _joint
        return fn(self.base, self.visual_out, x, attn_mask, rope)


def install_streams(backbone: Any, stream: str) -> None:
    cfg = backbone.config
    if stream not in ("mlp", "mhsa") or not (
        cfg.specialize_global_token_norms and cfg.qk_normalization and cfg.norm_type == "layernorm" and not cfg.qv_rank
    ):
        raise ValueError("Expected mlp or mhsa on the specialized J encoder with QK LayerNorm")
    for block in backbone.blocks:
        if stream == "mlp":
            block.mlp = StreamMLP(block.mlp)
        else:
            block.self_attention = StreamAttention(block.self_attention)
    # Each later visit overrides the norms by qualified parameter name.
    for i, group in enumerate(backbone.iteration_params):
        renamed = nn.ParameterDict()
        for key, p in group.named_parameters():
            if stream == "mlp":
                key = key.replace("mlp__norm__", "mlp__global_mlp__norm__").replace(
                    "mlp__visual_norm__", "mlp__visual_mlp__norm__"
                )
            else:
                key = key.replace("self_attention__", "self_attention__base__", 1)
            renamed[key] = p
        backbone.iteration_params[i] = renamed
