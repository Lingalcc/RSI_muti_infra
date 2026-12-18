import torch


def tokens(shape):
    return shape[0]


def inputs(shape, rng, device):
    def sample(*dims):
        return torch.randn(dims, generator=rng).to(device=device, dtype=torch.float16)

    n, d, f, e, hot = shape
    ids = torch.randint(e, (n, 2), generator=rng)
    ids[: n * hot // 100, 0] = 0
    ids[:, 1] = (ids[:, 0] + 1 + ids[:, 1] % (e - 1)) % e
    mix = torch.randn((n, 2), generator=rng).softmax(-1)
    return sample(n, d), sample(e, d, f) / d**0.5, sample(e, f, d) / f**0.5, ids.to(device), mix.to(device)


def run(x, up, down, ids, mix):
    y = torch.zeros_like(x, dtype=torch.float32)
    for slot in range(2):
        for e in range(len(up)):
            ix = torch.where(ids[:, slot] == e)[0]
            if ix.numel():
                z = torch.nn.functional.silu(x[ix] @ up[e]) @ down[e]
                y[ix] += z.float() * mix[ix, slot, None]
    return y.half()
