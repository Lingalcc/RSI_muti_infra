"""Starter uncompressed KV Cache (passes accuracy, but ratio=1.0 fails the <=0.35 memory compression gate)."""

from __future__ import annotations

from array import array
import math


class QuantizedKVCache:
    def __init__(self, head_dim: int) -> None:
        self.head_dim = head_dim
        self.k_blocks: list[array] = []
        self.v_blocks: list[array] = []

    def append_tokens(self, keys: list[list[float]], values: list[list[float]]) -> None:
        for k_vec, v_vec in zip(keys, values):
            self.k_blocks.append(array("f", k_vec))
            self.v_blocks.append(array("f", v_vec))

    def decode_attention(self, query: list[float]) -> list[float]:
        scale = 1.0 / math.sqrt(self.head_dim)
        logits: list[float] = []
        for k_vec in self.k_blocks:
            dot = 0.0
            for j in range(self.head_dim):
                dot += query[j] * k_vec[j]
            logits.append(dot * scale)

        max_l = max(logits)
        probs = [math.exp(x - max_l) for x in logits]
        denom = sum(probs)
        probs = [p / denom for p in probs]

        out = [0.0] * self.head_dim
        for p, v_vec in zip(probs, self.v_blocks):
            for j in range(self.head_dim):
                out[j] += p * v_vec[j]
        return out

    def storage_bytes(self) -> int:
        return sum(b.buffer_info()[1] * b.itemsize for b in self.k_blocks) + sum(
            b.buffer_info()[1] * b.itemsize for b in self.v_blocks
        )
