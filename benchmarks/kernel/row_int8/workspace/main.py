import torch


def run(x):
    values = x.float()
    peak = values.abs().amax(dim=1, keepdim=True)
    scale = torch.where(peak == 0, torch.ones_like(peak), peak / 127)
    q = torch.round(values / scale).clamp(-127, 127).to(torch.int8)
    return q, scale
