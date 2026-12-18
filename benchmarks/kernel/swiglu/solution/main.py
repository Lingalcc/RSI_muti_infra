import torch


def run(packed):
    gate, up = packed.chunk(2, dim=-1)
    return torch.nn.functional.silu(gate) * up
