import torch


def run(x, positions, cos, sin):
    r = cos.size(1) * 2
    c = cos.index_select(0, positions)[:, None]
    s = sin.index_select(0, positions)[:, None]
    a, b = x[..., :r].float().unflatten(-1, (-1, 2)).unbind(-1)
    y = torch.stack((a * c - b * s, a * s + b * c), -1).flatten(-2).half()
    return y if r == x.shape[-1] else torch.cat((y, x[..., r:]), -1)
