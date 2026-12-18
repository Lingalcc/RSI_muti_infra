"""Starter implementation for Fused Residual Add + RMSNorm (unfused multi-pass baseline)."""

from __future__ import annotations

import math
from typing import Any

from interface import EPS_DEFAULT


def fused_add_rmsnorm(x: Any, residual: Any, weight: Any, eps: float = EPS_DEFAULT) -> tuple[Any, Any]:
    try:
        import torch
        if isinstance(x, torch.Tensor):
            h = x + residual
            variance = h.to(torch.float32).pow(2).mean(dim=-1, keepdim=True)
            y = (h.to(torch.float32) / torch.sqrt(variance + eps)).to(x.dtype) * weight
            return y, h
    except Exception:
        pass

    # Multi-pass naive Python fallback
    num_tokens = len(x)
    hidden = len(weight)
    h_out: list[list[float]] = []
    for i in range(num_tokens):
        row = []
        for j in range(hidden):
            row.append(float(x[i][j]) + float(residual[i][j]))
        h_out.append(row)

    sq_rows: list[list[float]] = []
    for i in range(num_tokens):
        sq_row = []
        for j in range(hidden):
            sq_row.append(h_out[i][j] ** 2)
        sq_rows.append(sq_row)

    y_out: list[list[float]] = []
    for i in range(num_tokens):
        mean_sq = sum(sq_rows[i]) / float(hidden)
        denom = math.sqrt(mean_sq + eps)
        y_row = []
        for j in range(hidden):
            y_row.append((h_out[i][j] / denom) * float(weight[j]))
        y_out.append(y_row)

    return y_out, h_out
