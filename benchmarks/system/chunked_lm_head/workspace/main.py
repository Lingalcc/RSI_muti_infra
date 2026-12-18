import torch


def run(hidden, weight, labels):
    result = []
    for i in range(0, len(hidden), 64):
        logits = hidden[i : i + 64] @ weight.T
        logp = torch.log_softmax(logits.float(), dim=-1)
        result.append(-logp.gather(1, labels[i : i + 64, None]).squeeze(1))
    return torch.cat(result)
