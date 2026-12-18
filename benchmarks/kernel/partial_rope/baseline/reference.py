import torch


def inputs(shape, rng, device):
    def sample(*dims):
        return torch.randn(dims, generator=rng).to(device=device, dtype=torch.float16)

    n, h, d, r = shape
    angles = torch.rand((8192, r // 2), generator=rng) * 6.28
    positions = torch.randint(8192, (n,), generator=rng)
    return sample(n, h, d), positions.to(device), angles.cos().to(device), angles.sin().to(device)


def run(x, positions, cos, sin):
    r = 2 * cos.shape[1]
    c, s = cos[positions, None, :], sin[positions, None, :]
    a, b = x[:, :, :r:2].float(), x[:, :, 1:r:2].float()
    result = x.clone()
    result[:, :, :r:2] = a * c - b * s
    result[:, :, 1:r:2] = a * s + b * c
    return result
