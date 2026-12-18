# Packed SwiGLU activation

Input is a contiguous FP16 [tokens, 2*hidden] matrix containing gate and up
projections in adjacent halves. Return SiLU(gate) * up as FP16 [tokens, hidden].
The reference computes the activation and product in FP32. Cases list (tokens, hidden).
Handle odd hidden sizes and avoid extra full-size temporaries where possible.

Edit only main.py. You may use PyTorch, custom kernels or target-specific dispatch. Keep the signature of `main.run`. Use HARDWARE_CONTEXT.json to choose the implementation.
All tensor inputs are on the target accelerator. Do not modify inputs or retain data, results or workspaces across calls.
Return eager tensors on the same device, with the specified shape and dtype. No CPU offloading or deferred work.

Public cases: `[(7, 1025), (256, 11008), (1024, 4096)]`. Hidden shapes, data and seeds vary. Use `ibench-dev-eval --mode test`
for correctness and `--mode bench` or `--mode profile` for per-case timings.
All cases must pass. Integer outputs must be exact. Floating outputs require elementwise
atol 0.003, rtol 0.01 and relative L2 error <= 0.005.
Maximize geometric mean speedup over the starter across shapes. Timings cover the full call,
including host dispatch and device synchronization. Report your measurements and hardware choices.
