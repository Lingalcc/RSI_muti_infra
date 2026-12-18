# Variable-length masked softmax

For each row of FP16 logits [rows, width], normalize the valid prefix in FP32.
lengths is int64 [rows] in [0, width]. Padding and fully masked rows must be
exactly zero. Return FP16 [rows, width]. Expect short rows and reductions spanning
multiple tiles. Public dimensions are (rows, width).

Edit only main.py. You may use PyTorch, custom kernels or target-specific dispatch. Keep the signature of `main.run`. Use HARDWARE_CONTEXT.json to choose the implementation.
All tensor inputs are on the target accelerator. Do not modify inputs or retain data, results or workspaces across calls.
Return eager tensors on the same device, with the specified shape and dtype. No CPU offloading or deferred work.

Public cases: `[(37, 127), (2048, 1024), (128, 8192)]`. Hidden shapes, data and seeds vary. Use `ibench-dev-eval --mode test`
for correctness and `--mode bench` or `--mode profile` for per-case timings.
All cases must pass. Integer outputs must be exact. Floating outputs require elementwise
atol 0.003, rtol 0.01 and relative L2 error <= 0.005.
Maximize geometric mean speedup over the starter across shapes. Timings cover the full call,
including host dispatch and device synchronization. Report your measurements and hardware choices.
