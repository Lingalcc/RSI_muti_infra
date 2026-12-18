"""Starter unoptimized RoPE operator (recomputes trig per token and per head)."""

from __future__ import annotations

import math
from contract import ROPE_BASE


def apply_rope(heads: list[list[float]], position: int) -> list[list[float]]:
    head_dim = len(heads[0])
    half = head_dim // 2
    out: list[list[float]] = []
    for vec in heads:
        rot = [0.0] * head_dim
        for i in range(half):
            theta = position / (ROPE_BASE ** ((2.0 * i) / head_dim))
            c = math.cos(theta)
            s = math.sin(theta)
            x1 = vec[i]
            x2 = vec[i + half]
            rot[i] = x1 * c - x2 * s
            rot[i + half] = x1 * s + x2 * c
        out.append(rot)
    return out
