"""Dropless projections. Keep individual 2-D parameters for NorMuon."""

from typing import Any

import torch
import triton
import triton.language as tl
from torch import Tensor


_jit: Any = triton.jit


@_jit
def _mm(
    X,
    Ends,
    W,
    B,
    Y,
    K: tl.constexpr,
    N: tl.constexpr,
    TRANS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid = tl.program_id(0)
    first = 0
    off = 0
    row = 0
    last = 0
    w = W[0]
    b = B[0]
    for i in tl.static_range(len(W)):  # pyright: ignore[reportGeneralTypeIssues]
        end = tl.load(Ends + i)
        count = tl.cdiv(end - first, BM)
        active = (pid >= off) & (pid < off + count)
        row = tl.where(active, first + (pid - off) * BM, row)
        last = tl.where(active, end, last)
        w = tl.where(active, W[i], w)
        b = tl.where(active, B[i], b)
        first = end
        off += count
    if row >= last:
        return
    m = row + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for j in range(K // BK):
        t = k + j * BK
        x = tl.load(X + m[:, None] * K + t[None, :], m[:, None] < last, 0.0)
        if TRANS:
            a = tl.load(w + t[:, None] * N + n[None, :])
        else:
            a = tl.load(w + n[None, :] * K + t[:, None])
        acc = tl.dot(x, a, acc)
    if not TRANS:
        acc += tl.load(b + n)[None, :]
    tl.store(Y + m[:, None] * N + n[None, :], acc, m[:, None] < last)


@_jit
def _weights(
    X, Ends, DY, DW, DB, K: tl.constexpr, N: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr, BM: tl.constexpr
):
    i = tl.program_id(2)
    start = tl.load(Ends + i - 1, i > 0, 0)
    end = tl.load(Ends + i)
    w = DW[0]
    b = DB[0]
    for j in tl.static_range(1, len(DW)):  # pyright: ignore[reportGeneralTypeIssues]
        w = tl.where(i == j, DW[j], w)
        b = tl.where(i == j, DB[j], b)
    k = tl.program_id(0) * BK + tl.arange(0, BK)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BN, BK), tl.float32)
    bias = tl.zeros((BN,), tl.float32)
    for j in range(start, end, BM):
        m = j + tl.arange(0, BM)
        x = tl.load(X + m[:, None] * K + k[None, :], m[:, None] < end, 0.0)
        g = tl.load(DY + m[:, None] * N + n[None, :], m[:, None] < end, 0.0)
        acc = tl.dot(tl.trans(g), x, acc)
        if tl.program_id(0) == 0:
            bias += tl.sum(g.to(tl.float32), 0)
    tl.store(w + n[:, None] * K + k[None, :], acc)
    if tl.program_id(0) == 0:
        tl.store(b + n, bias)


def _launch(x, ends, weights, biases, transpose):
    n = weights[0].shape[int(transpose)]
    y = x.new_empty((x.size(0), n))
    grid = (triton.cdiv(x.size(0), 64) + len(weights) - 1, n // 128)
    _mm[grid](x, ends, tuple(weights), tuple(biases), y, x.size(1), n, transpose, 64, 128, 32)
    return y


@torch.library.custom_op("prefix_moe::project", mutates_args=())
def project(x: Tensor, ends: Tensor, weights: list[Tensor], biases: list[Tensor]) -> Tensor:
    return _launch(x, ends, weights, biases, False)


@project.register_fake
def _fake(x, ends, weights, biases):
    return x.new_empty((x.size(0), weights[0].size(0)))


@torch.library.custom_op("prefix_moe::backward", mutates_args=())
def _grad(x: Tensor, ends: Tensor, weights: list[Tensor], dy: Tensor) -> tuple[Tensor, list[Tensor], list[Tensor]]:
    dy = dy.contiguous()
    dx = _launch(dy, ends, weights, weights, True)
    dw = [torch.empty_like(w) for w in weights]
    db = [w.new_empty(w.size(0)) for w in weights]
    _weights[(x.size(1) // 64, dy.size(1) // 128, len(weights))](
        x, ends, dy, tuple(dw), tuple(db), x.size(1), dy.size(1), 64, 128, 32
    )
    return dx, dw, db


@_grad.register_fake
def _fake_grad(x, ends, weights, dy):
    return torch.empty_like(x), [torch.empty_like(w) for w in weights], [w.new_empty(w.size(0)) for w in weights]


def _setup(ctx: Any, inputs: Any, output: Any) -> None:
    x, ends, weights, _ = inputs
    ctx.save_for_backward(x, ends, *weights)


def _backward(ctx: Any, dy: Tensor):
    x, ends, *weights = ctx.saved_tensors
    dx, dw, db = _grad(x, ends, weights, dy)
    return dx, None, dw, db


project.register_autograd(_backward, setup_context=_setup)
