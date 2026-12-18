import torch


def run(prefix_k, prefix_v, q, k, v):
    keys = torch.cat((prefix_k, k), dim=2)
    values = torch.cat((prefix_v, v), dim=2)
    result = []
    for t, query in enumerate(q.split(1, dim=2)):
        pos = prefix_k.size(2) + t + 1
        if t:
            query = query + result[-1] * 0.125
        result.append(
            torch.nn.functional.scaled_dot_product_attention(query, keys[:, :, :pos], values[:, :, :pos])
        )
    return torch.cat(result, dim=2), keys, values
