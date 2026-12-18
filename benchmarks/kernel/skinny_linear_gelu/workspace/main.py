import torch


def run(x, weight, bias):
    y = (x @ weight.T).float() + bias.float()
    return (0.5 * y * (1 + torch.tanh(0.7978845608028654 * (y + 0.044715 * y**3)))).half()
