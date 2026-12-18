import math

import torch


def step(q, k, v, key_cache, value_cache, pos):
    key_cache[:, :, pos : pos + 1].copy_(k)
    value_cache[:, :, pos : pos + 1].copy_(v)
    group = q.shape[1] // k.shape[1]
    keys = key_cache[:, :, : pos + 1].repeat_interleave(group, dim=1)
    values = value_cache[:, :, : pos + 1].repeat_interleave(group, dim=1)
    scores = q @ keys.transpose(-1, -2) / math.sqrt(q.shape[-1])
    return torch.softmax(scores, dim=-1) @ values
