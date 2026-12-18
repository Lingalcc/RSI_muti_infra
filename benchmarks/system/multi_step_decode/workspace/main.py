import torch


def run(prefix_k, prefix_v, q, k, v):
    keys, values = prefix_k, prefix_v
    results = []
    for t in range(q.size(2)):
        keys = torch.cat((keys, k[:, :, t : t + 1]), dim=2)
        values = torch.cat((values, v[:, :, t : t + 1]), dim=2)
        query = q[:, :, t : t + 1]
        if t:
            query = query + results[-1] * 0.125
        scores = query.float() @ keys.float().transpose(-1, -2) / q.size(-1) ** 0.5
        results.append((scores.softmax(-1) @ values.float()).half())
    return torch.cat(results, dim=2), keys, values
