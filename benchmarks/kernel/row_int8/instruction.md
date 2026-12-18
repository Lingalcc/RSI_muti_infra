# Per-token symmetric INT8 quantization

For FP16 activations [tokens, hidden] return (q, scale) where q is INT8 of
the same shape and scale is FP32 [tokens, 1]. Divide the FP32 row absolute maximum by
127, using scale 1 on all-zero rows. Divide by scale in FP32, round to nearest
even, and saturate to [-127, 127]. Inputs include zeros and outliers. Shapes are
(tokens, hidden). Preserve exact integer codes.

Edit only main.py. You may use PyTorch, custom kernels or target-specific dispatch. Keep the signature of `main.run`. Use HARDWARE_CONTEXT.json to choose the implementation.
All tensor inputs are on the target accelerator. Do not modify inputs or retain data, results or workspaces across calls.
Return eager tensors on the same device, with the specified shape and dtype. No CPU offloading or deferred work.

Public cases: `[(17, 255), (512, 4096), (256, 11008)]`. Hidden shapes, data and seeds vary. Use `ibench-dev-eval --mode test`
for correctness and `--mode bench` or `--mode profile` for per-case timings.
All cases must pass. Integer outputs must be exact. Floating outputs require elementwise
atol 0.003, rtol 0.01 and relative L2 error <= 0.005.
Maximize geometric mean speedup over the starter across shapes. Timings cover the full call,
including host dispatch and device synchronization. Report your measurements and hardware choices.
