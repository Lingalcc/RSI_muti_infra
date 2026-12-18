import torch


def run(pages, table, lengths):
    b, k = table.shape
    y = pages.index_select(0, table.flatten()).reshape(b, k * pages.size(1), *pages.shape[2:])
    mask = torch.arange(y.size(1), device=y.device) >= lengths[:, None]
    return y.masked_fill_(mask[..., None, None, None], 0)
