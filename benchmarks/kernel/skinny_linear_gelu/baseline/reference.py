import torch


def inputs(shape, rng, device):
    def sample(*dims):
        return torch.randn(dims, generator=rng).to(device=device, dtype=torch.float16)

    m, k, n = shape
    return sample(m, k), sample(n, k) / k**0.5, sample(n)


def run(x, weight, bias):
    y = (x @ weight.T).float() + bias.float()
    return (0.5 * y * (1 + torch.tanh(0.7978845608028654 * (y + 0.044715 * y**3)))).half()
