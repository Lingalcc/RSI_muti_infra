import torch


def inputs(shape, rng, device):
    def sample(*dims):
        return torch.randn(dims, generator=rng).to(device=device, dtype=torch.float16)

    b, k, p, h, d = shape
    ids = torch.randint(2 * b * k, (b, k), generator=rng)
    lengths = torch.randint(p * k // 2, p * k + 1, (b,), generator=rng)
    lengths[0], lengths[-1] = 0, p * k
    ids[-1, 0] = ids[1, 0]
    return sample(2 * b * k, p, 2, h, d), ids.to(device), lengths.to(device)


def run(pages, table, lengths):
    rows = [pages[ids].flatten(0, 1) for ids in table.unbind()]
    result = torch.stack(rows)
    mask = torch.arange(result.shape[1], device=pages.device)[None, :] >= lengths[:, None]
    return result.masked_fill(mask[:, :, None, None, None], 0)


def check_invariants(out, args):
    _, _, lengths = args
    padding = torch.arange(out.shape[1], device=out.device) >= lengths[:, None]
    if torch.any(padding[..., None, None, None] & (out != 0)):
        raise ValueError("Padded cache entries must be zero")
