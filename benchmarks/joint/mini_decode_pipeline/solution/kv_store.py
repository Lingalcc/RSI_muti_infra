"""Oracle head-major pre-allocated KV Cache layout (`[kv_head][seq_pos][dim]`) for zero-copy GQA."""

from __future__ import annotations


class KVStore:
    def __init__(self, num_kv_heads: int, head_dim: int, max_seq_len: int) -> None:
        # Head-major layout so all query heads in a GQA group share one contiguous kv_head list!
        self.k_by_head: list[list[list[float]]] = [[] for _ in range(num_kv_heads)]
        self.v_by_head: list[list[list[float]]] = [[] for _ in range(num_kv_heads)]

    def append(self, k_step: list[list[float]], v_step: list[list[float]]) -> None:
        for h_idx, (kh, vh) in enumerate(zip(k_step, v_step)):
            self.k_by_head[h_idx].append(kh)
            self.v_by_head[h_idx].append(vh)
