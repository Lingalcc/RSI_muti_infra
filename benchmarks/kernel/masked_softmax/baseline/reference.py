import torch


def inputs(shape, rng, device):
    def sample(*dims):
        return torch.randn(dims, generator=rng).to(device=device, dtype=torch.float16)

    n, d = shape
    lengths = torch.randint(d + 1, (n,), generator=rng)
    lengths[:3] = torch.tensor([0, 1, d])
    return sample(n, d) * 3, lengths.to(device)


def run(x, lengths):
    valid = torch.arange(x.size(1), device=x.device) < lengths[:, None]
    z = x.float().masked_fill(~valid, -torch.inf)
    maximum = z.amax(-1, keepdim=True).masked_fill(lengths[:, None] == 0, 0)
    numerator = torch.exp(z - maximum)
    return (numerator / numerator.sum(-1, keepdim=True).clamp_min(1)).half()


def check_invariants(out, args):
    _, lengths = args
    padding = torch.arange(out.shape[1], device=out.device) >= lengths[:, None]
    if torch.any(padding & (out != 0)):
        raise ValueError("Masked entries must be exactly zero")
