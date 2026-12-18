"""Starter KV Store (reallocates and copies historical lists on every append)."""

from __future__ import annotations


class KVStore:
    def __init__(self, num_kv_heads: int, head_dim: int, max_seq_len: int) -> None:
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.k_history: list[list[list[float]]] = []
        self.v_history: list[list[list[float]]] = []

    def append(self, k_step: list[list[float]], v_step: list[list[float]]) -> None:
        # Naive O(T) full-history list copy per token step
        self.k_history = [*self.k_history, [list(h) for h in k_step]]
        self.v_history = [*self.v_history, [list(h) for h in v_step]]
