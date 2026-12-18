# Optimize a CUDA grouped-query decode step

Edit only `decode.py`. Preserve the signature of `step`. Each call appends K and V
at index pos in the two preallocated caches, then returns scaled dot-product attention
over indices 0 through pos inclusive. Adjacent groups of Hq / Hkv query heads share a KV head.
Inputs are contiguous CUDA float16 tensors. Shapes are q [B,Hq,1,D], k and v [B,Hkv,1,D],
and each cache [B,Hkv,capacity,D]. Hq is divisible by Hkv. Return a CUDA float16 tensor
with the shape of q. Do not change any other cache locations or inputs. The harness
times the entire append and attention step, including all necessary layout conversions.
Do not reuse results across calls. All work must finish on the current CUDA stream.
The tolerance is atol=0.002, rtol=0.005 and cosine similarity >=0.9999.

Use `ibench-dev-eval --mode test` or `--mode bench`. Report the changes and measurements.
