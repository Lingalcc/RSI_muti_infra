import torch


def inputs(shape, rng, device):
    def sample(*dims):
        return torch.randn(dims, generator=rng).to(device=device, dtype=torch.float16)

    n, h = shape
    x = sample(n, h)
    x[0].zero_()
    x[1::5, 0] = 80
    return (x,)


def run(x):
    values = x.float()
    peak = values.abs().amax(dim=1, keepdim=True)
    scale = torch.where(peak == 0, torch.ones_like(peak), peak / 127)
    q = torch.round(values / scale).clamp(-127, 127).to(torch.int8)
    return q, scale
