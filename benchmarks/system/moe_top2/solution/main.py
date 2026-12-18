import torch


def run(x, up, down, ids, mix):
    order = torch.argsort(ids.flatten())
    counts = torch.bincount(ids.flatten(), minlength=len(up)).tolist()
    packed = x.index_select(0, order // 2)
    chunks = packed.split(counts)
    y = torch.cat(
        [torch.nn.functional.silu(row @ up[i]) @ down[i] for i, row in enumerate(chunks) if len(row)]
    )
    restored = torch.empty_like(y).index_copy_(0, order, y)
    return (restored.view(len(x), 2, -1) * mix[..., None]).sum(1).half()
