"""Small stopping heads for frozen, aligned representations."""

import torch
from policy import norm, predict, tail


def proto_input(z, y, centers):
    sim = norm(y) @ centers.T
    top = sim.topk(2).values
    logp = (sim * 16).log_softmax(-1)
    entropy = -(logp.exp() * logp).sum(-1)
    return torch.cat([z, top[:, :1] * 10, (top[:, :1] - top[:, 1:]) * 30, entropy[:, None]], 1)


def risk(kind, z, y, i, head, weights):
    raw = z[:, 0]
    if kind in ("J", "K"):
        return predict(raw, weights[kind][i]).flatten()
    features = proto_input(raw, y[:, 0], weights["centers"])
    semantic = predict(features, weights["L"][i]).flatten().sigmoid()
    if kind == "L":
        return semantic
    assert kind == "M"
    spatial = tail(predict(z[:, 1:], head["p"]).squeeze(-1))
    return torch.maximum(semantic / weights["sem"], spatial / weights["patch"])
