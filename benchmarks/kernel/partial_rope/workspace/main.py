def run(x, positions, cos, sin):
    r = 2 * cos.shape[1]
    c, s = cos[positions, None, :], sin[positions, None, :]
    a, b = x[:, :, :r:2].float(), x[:, :, 1:r:2].float()
    result = x.clone()
    result[:, :, :r:2] = a * c - b * s
    result[:, :, 1:r:2] = a * s + b * c
    return result
