"""Oracle INT8 Per-Token Quantized KV Cache with Transposed V-Layout & Hoisted Scale Dot-Product."""

from __future__ import annotations

from array import array
import math
import operator


class QuantizedKVCache:
    def __init__(self, head_dim: int) -> None:
        self.head_dim = head_dim
        self.inv_sqrt_d = 1.0 / math.sqrt(head_dim)
        self.k_int8: list[array] = []
        # Transposed V layout: `v_cols[dim_idx]` is a contiguous INT8 array across tokens!
        self.v_cols: list[array] = [array("b") for _ in range(head_dim)]
        self.k_scales = array("f")
        self.v_scales = array("f")

    def append_tokens(self, keys: list[list[float]], values: list[list[float]]) -> None:
        k_int8_append = self.k_int8.append
        ks_append = self.k_scales.append
        vs_append = self.v_scales.append
        v_cols = self.v_cols

        for k_vec, v_vec in zip(keys, values):
            k_abs = max(-min(k_vec), max(k_vec), 1e-8)
            ks_append(k_abs / 127.0)
            inv_k = 127.0 / k_abs
            k_int8_append(array("b", [int(x * inv_k) for x in k_vec]))

            v_abs = max(-min(v_vec), max(v_vec), 1e-8)
            vs_append(v_abs / 127.0)
            inv_v = 127.0 / v_abs
            for j, vj in enumerate(v_vec):
                v_cols[j].append(int(vj * inv_v))

    def decode_attention(self, query: list[float]) -> list[float]:
        dot_fn = getattr(math, "sumprod", None)
        q_scaled = [qj * self.inv_sqrt_d for qj in query]

        if dot_fn is not None:
            logits = [dot_fn(q_scaled, k_q) * k_sc for k_q, k_sc in zip(self.k_int8, self.k_scales)]
        else:
            mul_op = operator.mul
            logits = [sum(map(mul_op, q_scaled, k_q)) * k_sc for k_q, k_sc in zip(self.k_int8, self.k_scales)]

        max_l = max(logits)
        exp_fn = math.exp
        probs = [exp_fn(x - max_l) for x in logits]
        inv_sum = 1.0 / sum(probs)

        weighted_scales = [p * inv_sum * v_sc for p, v_sc in zip(probs, self.v_scales)]
        if dot_fn is not None:
            return [dot_fn(weighted_scales, v_col) for v_col in self.v_cols]
        mul_op = operator.mul
        return [sum(map(mul_op, weighted_scales, v_col)) for v_col in self.v_cols]

    def storage_bytes(self) -> int:
        k_bytes = sum(b.buffer_info()[1] * b.itemsize for b in self.k_int8)
        v_bytes = sum(c.buffer_info()[1] * c.itemsize for c in self.v_cols)
        scale_bytes = (
            self.k_scales.buffer_info()[1] * self.k_scales.itemsize
            + self.v_scales.buffer_info()[1] * self.v_scales.itemsize
        )
        return k_bytes + v_bytes + scale_bytes
