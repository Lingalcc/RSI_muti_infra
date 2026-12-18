"""Starter DecodeEngine (naively duplicates KV heads via repeat_interleave every step)."""

from __future__ import annotations

import math
from kv_store import KVStore
from rope_op import apply_rope


class DecodeEngine:
    def __init__(self, num_q_heads: int, num_kv_heads: int, head_dim: int, max_seq_len: int) -> None:
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.group_size = num_q_heads // num_kv_heads
        self.head_dim = head_dim
        self.kv = KVStore(num_kv_heads, head_dim, max_seq_len)
        self.position = 0

    def step(
        self,
        q: list[list[float]],
        k: list[list[float]],
        v: list[list[float]],
    ) -> list[float]:
        q_rot = apply_rope(q, self.position)
        k_rot = apply_rope(k, self.position)
        self.kv.append(k_rot, v)
        self.position += 1

        # Naive repeat_interleave expansion across full sequence history every step!
        expanded_k: list[list[list[float]]] = []
        expanded_v: list[list[list[float]]] = []
        for t in range(self.position):
            k_t = []
            v_t = []
            for kv_h in range(self.num_kv_heads):
                for _ in range(self.group_size):
                    k_t.append(list(self.kv.k_history[t][kv_h]))
                    v_t.append(list(self.kv.v_history[t][kv_h]))
            expanded_k.append(k_t)
            expanded_v.append(v_t)

        scale = 1.0 / math.sqrt(self.head_dim)
        flat_out: list[float] = []
        for qh in range(self.num_q_heads):
            q_vec = q_rot[qh]
            logits = []
            for t in range(self.position):
                dot = sum(q_vec[d] * expanded_k[t][qh][d] for d in range(self.head_dim))
                logits.append(dot * scale)
            m = max(logits)
            exps = [math.exp(l - m) for l in logits]
            s = sum(exps)
            head_out = [0.0] * self.head_dim
            for t in range(self.position):
                w = exps[t] / s
                for d in range(self.head_dim):
                    head_out[d] += w * expanded_v[t][qh][d]
            flat_out.extend(head_out)

        return flat_out
