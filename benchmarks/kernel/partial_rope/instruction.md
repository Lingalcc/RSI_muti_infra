# Position-indexed partial rotary embedding

Input x is FP16 [tokens, heads, D]. For each token use positions[t] (int64)
to index FP32 cos and sin tables [8192, R/2]. Rotate adjacent even/odd pairs
in the first R channels by (a*c-b*s, a*s+b*c), preserving the remaining channels.
Return FP16 with the shape of x. Positions can repeat and need not be ordered.
Cases list (tokens, heads, D, R).

Edit only main.py. You may use PyTorch, custom kernels or target-specific dispatch. Keep the signature of `main.run`. Use HARDWARE_CONTEXT.json to choose the implementation.
All tensor inputs are on the target accelerator. Do not modify inputs or retain data, results or workspaces across calls.
Return eager tensors on the same device, with the specified shape and dtype. No CPU offloading or deferred work.

Public cases: `[(17, 4, 64, 32), (512, 16, 128, 128), (2048, 16, 128, 64)]`. Hidden shapes, data and seeds vary. Use `ibench-dev-eval --mode test`
for correctness and `--mode bench` or `--mode profile` for per-case timings.
All cases must pass. Integer outputs must be exact. Floating outputs require elementwise
atol 0.003, rtol 0.01 and relative L2 error <= 0.005.
Maximize geometric mean speedup over the starter across shapes. Timings cover the full call,
including host dispatch and device synchronization. Report your measurements and hardware choices.
