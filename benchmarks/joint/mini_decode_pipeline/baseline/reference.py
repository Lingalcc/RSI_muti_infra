"""Reference ground-truth implementation and workload generator for `joint/mini_decode_pipeline`."""

from __future__ import annotations

import math
import random

ROPE_BASE = 10000.0


def generate_decode_workload(num_steps: int, num_q_heads: int, num_kv_heads: int, head_dim: int, seed: int):
    rng = random.Random(seed)
    steps = []
    for _ in range(num_steps):
        q = [[rng.uniform(-1.0, 1.0) for _ in range(head_dim)] for _ in range(num_q_heads)]
        k = [[rng.uniform(-1.0, 1.0) for _ in range(head_dim)] for _ in range(num_kv_heads)]
        v = [[rng.uniform(-1.0, 1.0) for _ in range(head_dim)] for _ in range(num_kv_heads)]
        steps.append((q, k, v))
    return steps


def _rope(heads: list[list[float]], pos: int) -> list[list[float]]:
    d = len(heads[0])
    half = d // 2
    out = []
    for vec in heads:
        r = [0.0] * d
        for i in range(half):
            th = pos / (ROPE_BASE ** ((2.0 * i) / d))
            c, s = math.cos(th), math.sin(th)
            r[i] = vec[i] * c - vec[i + half] * s
            r[i + half] = vec[i] * s + vec[i + half] * c
        out.append(r)
    return out


class ReferenceDecodeEngine:
    def __init__(self, num_q_heads: int, num_kv_heads: int, head_dim: int, max_seq_len: int) -> None:
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.group_size = num_q_heads // num_kv_heads
        self.head_dim = head_dim
        self.k_hist: list[list[list[float]]] = []
        self.v_hist: list[list[list[float]]] = []
        self.pos = 0

    def step(self, q: list[list[float]], k: list[list[float]], v: list[list[float]]) -> list[float]:
        qr = _rope(q, self.pos)
        kr = _rope(k, self.pos)
        self.k_hist = [*self.k_hist, [list(h) for h in kr]]
        self.v_hist = [*self.v_hist, [list(h) for h in v]]
        self.pos += 1

        exp_k = []
        exp_v = []
        for t in range(self.pos):
            kt, vt = [], []
            for kvh in range(self.num_kv_heads):
                for _ in range(self.group_size):
                    kt.append(list(self.k_hist[t][kvh]))
                    vt.append(list(self.v_hist[t][kvh]))
            exp_k.append(kt)
            exp_v.append(vt)

        scale = 1.0 / math.sqrt(self.head_dim)
        out: list[float] = []
        for qh in range(self.num_q_heads):
            qv = qr[qh]
            logits = [sum(qv[d] * exp_k[t][qh][d] for d in range(self.head_dim)) * scale for t in range(self.pos)]
            m = max(logits)
            exps = [math.exp(l - m) for l in logits]
            inv_s = 1.0 / sum(exps)
            hout = [0.0] * self.head_dim
            for t in range(self.pos):
                w = exps[t] * inv_s
                for d in range(self.head_dim):
                    hout[d] += w * exp_v[t][qh][d]
            out.extend(hout)
        return out
