# Paged KV block-table gather

pages is FP16 [pool, page_size, 2, heads, D]. table [B, blocks] and lengths [B]
are int64. Copy page table[b,j] to logical block j in request b. Return dense
FP16 [B, blocks*page_size, 2, heads, D], zeroing all tokens >= lengths[b].
Requests may share pages and have zero length. Cases give (B, blocks, page_size, heads, D).
The pool has twice as many pages as table entries.

Edit only main.py. You may use PyTorch, custom kernels or target-specific dispatch. Keep the signature of `main.run`. Use HARDWARE_CONTEXT.json to choose the implementation.
All tensor inputs are on the target accelerator. Do not modify inputs or retain data, results or workspaces across calls.
Return eager tensors on the same device, with the specified shape and dtype. No CPU offloading or deferred work.

Public cases: `[(3, 5, 8, 2, 64), (16, 64, 16, 4, 64), (4, 256, 16, 4, 128)]`. Hidden shapes, data and seeds vary. Use `ibench-dev-eval --mode test`
for correctness and `--mode bench` or `--mode profile` for per-case timings.
All cases must pass. Integer outputs must be exact. Floating outputs require elementwise
atol 0.003, rtol 0.01 and relative L2 error <= 0.005.
Maximize geometric mean speedup over the starter across shapes. Timings cover the full call,
including host dispatch and device synchronization. Report your measurements and hardware choices.
