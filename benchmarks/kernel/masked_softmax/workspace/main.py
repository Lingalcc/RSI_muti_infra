import torch


def run(x, lengths):
    valid = torch.arange(x.size(1), device=x.device) < lengths[:, None]
    z = x.float().masked_fill(~valid, -torch.inf)
    maximum = z.amax(-1, keepdim=True).masked_fill(lengths[:, None] == 0, 0)
    numerator = torch.exp(z - maximum)
    return (numerator / numerator.sum(-1, keepdim=True).clamp_min(1)).half()
