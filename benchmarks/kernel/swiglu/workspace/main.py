import torch


def run(packed):
    gate, up = packed.float().chunk(2, dim=-1)
    return (gate * torch.sigmoid(gate) * up).half()
