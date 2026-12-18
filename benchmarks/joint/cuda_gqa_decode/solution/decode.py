from torch.nn.functional import scaled_dot_product_attention


def step(q, k, v, key_cache, value_cache, pos):
    key_cache[:, :, pos : pos + 1].copy_(k)
    value_cache[:, :, pos : pos + 1].copy_(v)
    batch, _, _, dim = q.shape
    queries = q.view(batch, k.shape[1], -1, dim)
    out = scaled_dot_product_attention(queries, key_cache[:, :, : pos + 1], value_cache[:, :, : pos + 1])
    return out.reshape_as(q)
