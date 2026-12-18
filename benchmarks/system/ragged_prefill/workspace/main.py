import torch


def run(q, k, v, lengths):
    rows = []
    offset = 0
    for n in lengths:
        a, b, c = [t[offset : offset + n].transpose(0, 1).float() for t in (q, k, v)]
        scores = a @ b.transpose(-1, -2) / q.shape[-1] ** 0.5
        mask = torch.ones(n, n, device=q.device, dtype=torch.bool).triu(1)
        p = scores.masked_fill(mask, -torch.inf).softmax(-1)
        rows.append((p @ c).transpose(0, 1).half())
        offset += n
    return torch.cat(rows)
