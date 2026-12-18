"""Reference uncompressed KV Cache & trace generator."""

from __future__ import annotations

from array import array
import math
import random


def generate_kv_trace(prefill_len: int, decode_steps: int, head_dim: int, seed: int):
    rng = random.Random(seed)
    prefill_k = [[rng.uniform(-1.2, 1.2) for _ in range(head_dim)] for _ in range(prefill_len)]
    prefill_v = [[rng.uniform(-1.2, 1.2) for _ in range(head_dim)] for _ in range(prefill_len)]
    decode_items = []
    for _ in range(decode_steps):
        q = [rng.uniform(-1.0, 1.0) for _ in range(head_dim)]
        k_new = [rng.uniform(-1.2, 1.2) for _ in range(head_dim)]
        v_new = [rng.uniform(-1.2, 1.2) for _ in range(head_dim)]
        decode_items.append((q, k_new, v_new))
    return prefill_k, prefill_v, decode_items


class ReferenceFP32KVCache:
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
        logits = []
        for k_vec in self.k_blocks:
            dot = 0.0
            for j in range(self.head_dim):
                dot += query[j] * k_vec[j]
            logits.append(dot * scale)
        max_l = max(logits)
        probs = [math.exp(x - max_l) for x in logits]
        inv_s = 1.0 / sum(probs)
        probs = [p * inv_s for p in probs]

        out = [0.0] * self.head_dim
        for p, v_vec in zip(probs, self.v_blocks):
            for j in range(self.head_dim):
                out[j] += p * v_vec[j]
        return out

    def storage_bytes(self) -> int:
        return len(self.k_blocks) * self.head_dim * 4 * 2
