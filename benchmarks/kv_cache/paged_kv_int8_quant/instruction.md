# Task: Stateful KV Cache Quantization & Decode (`kv_cache/paged_kv_int8_quant`)

## Objective
Optimize `QuantizedKVCache` in `kv_cache.py` across **memory footprint**, **decode throughput**, and **attention output quality**.

The cache manages a sequence of Key/Value vectors of dimension `head_dim`:
- `append_tokens(keys, values)`: Append 1 or more `[head_dim]` float vectors into the cache.
- `decode_attention(query)`: Compute scaled dot-product attention $\text{softmax}\left(\frac{q K^\top}{\sqrt{d}}\right) V$ returning a `[head_dim]` float list.
- `storage_bytes()`: Return exact byte footprint of stored KV buffers (verified by the evaluator against raw buffer types such as `array('b')` / `torch.int8` + float scales).

## Multi-Objective Constraints
1. **Memory Compression Gate**: `storage_bytes() / fp32_baseline_bytes <= 0.35` (e.g., 1-byte INT8 storage per element + per-token float32 scale achieves ~`0.27x` of FP32!). Note: the starter workspace stores uncompressed float32 (`ratio = 1.0`) and **fails** this constraint until quantized!
2. **Quality Retention Gate**: `cosine_similarity >= 0.999` and `max_abs_err <= 0.025` across multi-step Prefill + Decode sequences.
3. **Speedup Reward**: Faster `append + decode_attention` execution yields higher reward!
