import torch


def run(x, lengths):
    mask = torch.arange(x.size(1), device=x.device) >= lengths[:, None]
    p = torch.softmax(x.masked_fill(mask, -65504), -1, dtype=torch.float32)
    return p.masked_fill(mask, 0).half()
