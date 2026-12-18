import torch


def run(pages, table, lengths):
    rows = [pages[ids].flatten(0, 1) for ids in table.unbind()]
    result = torch.stack(rows)
    mask = torch.arange(result.shape[1], device=pages.device)[None, :] >= lengths[:, None]
    return result.masked_fill(mask[:, :, None, None, None], 0)
