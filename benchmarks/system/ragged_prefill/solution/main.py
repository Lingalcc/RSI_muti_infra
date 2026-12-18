import torch


def run(q, k, v, lengths):
    # Batch equal-length prompts and restore arrival order.
    groups = {}
    for i, n in enumerate(lengths):
        groups.setdefault(n, []).append(i)
    split = [t.split(lengths) for t in (q, k, v)]
    results = [None] * len(lengths)
    for ids in groups.values():
        inputs = [torch.stack([chunks[i] for i in ids]).transpose(1, 2) for chunks in split]
        y = torch.nn.functional.scaled_dot_product_attention(*inputs, is_causal=True)
        for i, row in zip(ids, y.transpose(1, 2).unbind()):
            results[i] = row
    return torch.cat(results)
