"""Oracle pre-computed RoPE frequency table eliminating per-token trig overhead."""

from __future__ import annotations

import math
from contract import ROPE_BASE


class RoPETable:
    def __init__(self, head_dim: int, max_seq_len: int) -> None:
        self.half = head_dim // 2
        inv_freq = [1.0 / (ROPE_BASE ** ((2.0 * i) / head_dim)) for i in range(self.half)]
        self.cos_table = [[math.cos(pos * f) for f in inv_freq] for pos in range(max_seq_len)]
        self.sin_table = [[math.sin(pos * f) for f in inv_freq] for pos in range(max_seq_len)]

    def apply(self, heads: list[list[float]], position: int) -> list[list[float]]:
        cos_row = self.cos_table[position]
        sin_row = self.sin_table[position]
        half = self.half
        out: list[list[float]] = []
        for vec in heads:
            first = [vec[i] * cos_row[i] - vec[i + half] * sin_row[i] for i in range(half)]
            second = [vec[i] * sin_row[i] + vec[i + half] * cos_row[i] for i in range(half)]
            out.append(first + second)
        return out
