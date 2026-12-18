import torch


MAX_TEMP_MIB = 64


def tokens(shape):
    return shape[0]


def inputs(shape, rng, device):
    def sample(*dims):
        return torch.randn(dims, generator=rng).to(device=device, dtype=torch.float16)

    n, d, v = shape
    labels = torch.randint(v, (n,), generator=rng)
    return sample(n, d), sample(v, d) / d**0.5, labels.to(device)


def run(hidden, weight, labels):
    result = []
    for i in range(0, len(hidden), 64):
        logits = hidden[i : i + 64] @ weight.T
        logp = torch.log_softmax(logits.float(), dim=-1)
        result.append(-logp.gather(1, labels[i : i + 64, None]).squeeze(1))
    return torch.cat(result)
