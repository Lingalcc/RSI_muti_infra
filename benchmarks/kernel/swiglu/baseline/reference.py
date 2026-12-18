import torch


def inputs(shape, rng, device):
    def sample(*dims):
        return torch.randn(dims, generator=rng).to(device=device, dtype=torch.float16)

    n, h = shape
    return (sample(n, 2 * h),)


def run(packed):
    gate, up = packed.float().chunk(2, dim=-1)
    return (gate * torch.sigmoid(gate) * up).half()
