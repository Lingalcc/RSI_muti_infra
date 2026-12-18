import torch


def run(x, up, down, ids, mix):
    y = torch.zeros_like(x, dtype=torch.float32)
    for slot in range(2):
        for e in range(len(up)):
            ix = torch.where(ids[:, slot] == e)[0]
            if ix.numel():
                z = torch.nn.functional.silu(x[ix] @ up[e]) @ down[e]
                y[ix] += z.float() * mix[ix, slot, None]
    return y.half()
