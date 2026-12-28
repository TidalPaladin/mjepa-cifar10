"""Label-free exit heads. Inputs contain CLS followed by visual tokens only."""

import torch
from torch.nn import functional as F


def norm(x):
    return F.normalize(x.float(), dim=-1)


def err(x, y):
    return 1 - (norm(x) * norm(y)).sum(-1)


def local(x):
    n = int(x.size(1) ** 0.5)
    z = norm(x).reshape(len(x), n, n, -1)
    h = (z[:, :, :-1] * z[:, :, 1:]).sum(-1)
    v = (z[:, :-1] * z[:, 1:]).sum(-1)
    return torch.stack(
        [F.pad(h, (0, 1)), F.pad(h, (1, 0)), F.pad(v, (0, 0, 0, 1)), F.pad(v, (0, 0, 1, 0))], -1
    ).flatten(1, 2)


def adapt(x, q):
    if q is None:
        return x.float()
    y = x.float() @ q["map"] + x.float()
    return torch.cat([y[:, :1] + q["bc"], y[:, 1:] + q["bp"]], 1)


def predict(x, g):
    a, b, c, d, mean, std = g
    return (F.silu(x.float() @ a + b) @ c + d) * std + mean


def entropy(x, w):
    logp = (x.float() @ w[0] + w[1]).log_softmax(-1)
    return -(logp.exp() * logp).sum(-1)


def tail(x):
    return x.topk(int(0.05 * (x.size(1) - 1)) + 1).values[:, -1]


def score(method, x, y, prev, q, scales):
    if method in "BCD":
        z = x if method != "D" else y
        if prev is None:
            return None, z
        if method == "B":
            return err(z[:, 0], prev[:, 0]), z
        patch = err(z[:, 1:], prev[:, 1:]).mean(-1)
        if method == "C":
            return patch, z
        return torch.maximum(err(z[:, 0], prev[:, 0]), patch), z
    if method == "I":
        a = entropy(x[:, 0], q["ic"])
        b = tail(entropy(x[:, 1:], q["ip"]))
        return torch.maximum(a / scales["ic"], b / scales["ip"]), None
    if method != "F":
        a = predict(x[:, 0], q["c"]).flatten()
        if method == "E":
            return a, None
    key = "h" if method == "H" else "p"
    b = tail(predict(x[:, 1:], q[key]).squeeze(-1))
    if method == "F":
        return b, None
    return torch.maximum(a / scales["c"], b / scales[key]), None
