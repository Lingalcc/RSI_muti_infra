import torch


def run(hidden, weight, labels):
    # Allow room for FP16 logits, FP32 input, log-softmax output and allocator rounding.
    tile = min(512, (48 * 1024**2) // (12 * len(weight)))
    out = torch.empty(len(hidden), device=hidden.device, dtype=torch.float32)
    for i in range(0, len(hidden), tile):
        part = hidden[i : i + tile]
        out[i : i + tile] = torch.nn.functional.cross_entropy(
            (part @ weight.T).float(), labels[i : i + tile], reduction="none"
        )
    return out
