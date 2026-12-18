"""Reference baseline implementation for on-device calibration and numerical ground truth."""

from __future__ import annotations

import math
import random
from typing import Any


def generate_workload(num_tokens: int, hidden_size: int, seed: int) -> tuple[Any, Any, Any]:
    from ibench.kits import detect_active_backend

    backend = detect_active_backend()
    if backend == "cpu":
        rng = random.Random(seed)
        x = [[rng.uniform(-1.5, 1.5) for _ in range(hidden_size)] for _ in range(num_tokens)]
        r = [[rng.uniform(-1.5, 1.5) for _ in range(hidden_size)] for _ in range(num_tokens)]
        w = [rng.uniform(0.5, 1.5) for _ in range(hidden_size)]
        return x, r, w

    import torch

    device = "npu" if backend == "ascend_npu" else "cuda"
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((num_tokens, hidden_size), generator=g, dtype=torch.float16).to(device)
    r = torch.randn((num_tokens, hidden_size), generator=g, dtype=torch.float16).to(device)
    w = torch.randn((hidden_size,), generator=g, dtype=torch.float16).to(device)
    return x, r, w


def reference_add_rmsnorm(x: Any, residual: Any, weight: Any, eps: float = 1e-6) -> tuple[Any, Any]:
    try:
        import torch

        if isinstance(x, torch.Tensor):
            h = x + residual
            variance = h.to(torch.float32).pow(2).mean(dim=-1, keepdim=True)
            y = (h.to(torch.float32) / torch.sqrt(variance + eps)).to(x.dtype) * weight
            return y, h
    except Exception:
        pass

    num_tokens = len(x)
    hidden = len(weight)
    h_out = [[float(x[i][j]) + float(residual[i][j]) for j in range(hidden)] for i in range(num_tokens)]
    sq_rows = [[h_out[i][j] ** 2 for j in range(hidden)] for i in range(num_tokens)]
    y_out = []
    for i in range(num_tokens):
        denom = math.sqrt(sum(sq_rows[i]) / float(hidden) + eps)
        y_out.append([(h_out[i][j] / denom) * float(weight[j]) for j in range(hidden)])
    return y_out, h_out
