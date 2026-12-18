"""Oracle Joint DecodeEngine: Precomputed RoPE + Head-Major Zero-Copy KV + Direct GQA Group Sharing."""

from __future__ import annotations

import math
import operator
from kv_store import KVStore
from rope_op import RoPETable


class DecodeEngine:
    def __init__(self, num_q_heads: int, num_kv_heads: int, head_dim: int, max_seq_len: int) -> None:
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.group_size = num_q_heads // num_kv_heads
        self.head_dim = head_dim
        self.inv_sqrt_d = 1.0 / math.sqrt(head_dim)
        self.rope = RoPETable(head_dim, max_seq_len + 16)
        self.kv = KVStore(num_kv_heads, head_dim, max_seq_len + 16)
        self.position = 0

    def step(
        self,
        q: list[list[float]],
        k: list[list[float]],
        v: list[list[float]],
    ) -> list[float]:
        pos = self.position
        q_rot = self.rope.apply(q, pos)
        k_rot = self.rope.apply(k, pos)
        self.kv.append(k_rot, v)
        self.position = pos + 1

        mul_op = operator.mul
        exp_fn = math.exp
        scale = self.inv_sqrt_d
        flat_out: list[float] = []

        # Process by KV head group directly — zero `repeat_interleave` memory duplication!
        for kv_h in range(self.num_kv_heads):
            k_seq = self.kv.k_by_head[kv_h]
            v_seq = self.kv.v_by_head[kv_h]
            q_start = kv_h * self.group_size
            for qh in range(q_start, q_start + self.group_size):
                q_scaled = [x * scale for x in q_rot[qh]]
                logits = [sum(map(mul_op, q_scaled, kt)) for kt in k_seq]
                m = max(logits)
                exps = [exp_fn(l - m) for l in logits]
                inv_s = 1.0 / sum(exps)
                weights = [e * inv_s for e in exps]

                head_out = [0.0] * self.head_dim
                for w, vt in zip(weights, v_seq):
                    head_out = [o + w * vd for o, vd in zip(head_out, vt)]
                flat_out.extend(head_out)

        return flat_out
