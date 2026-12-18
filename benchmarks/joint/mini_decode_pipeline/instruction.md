# Task: Joint Decode Pipeline Co-Optimization (`joint/mini_decode_pipeline`)

## Objective
Jointly optimize the multi-module autoregressive decode pipeline across `rope_op.py`, `kv_store.py`, and `pipeline.py` (while preserving the `DecodeEngine` external API defined in `contract.py`).

In each autoregressive decode step at `position`:
1. Apply Rotary Position Embedding (`RoPE`) to `q` (`[num_q_heads, head_dim]`) and `k` (`[num_kv_heads, head_dim]`).
2. Append `(k_rot, v)` into the stateful KV Cache.
3. Compute **Grouped-Query Attention (GQA)** across all cached positions `0..position`, where every group of `num_q_heads // num_kv_heads` query heads shares one KV head, and return flattened `[num_q_heads * head_dim]`.

## Bottlenecks in the Starter Code
- `rope_op.py` recomputes trigonometric `cos/sin` frequencies from scratch on every head and every step.
- `kv_store.py` copies and concatenates the entire historical KV buffer on every `append` ($O(T^2)$ allocations across $T$ steps).
- `pipeline.py` materializes duplicated KV heads (`repeat_interleave` from `num_kv_heads` to `num_q_heads`) at every step instead of sharing KV heads directly across the GQA query group!

Co-optimizing all three modules together unlocks a large compound speedup. Do **NOT** modify `contract.py`.
