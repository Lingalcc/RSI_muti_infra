import torch


def run(x):
    peak = x.abs().amax(1, keepdim=True).float()
    scale = (peak / 127).masked_fill_(peak == 0, 1)
    return (x / scale).round_().to(torch.int8), scale
