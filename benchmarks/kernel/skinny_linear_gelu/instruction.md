# Small-batch linear projection with GELU

Compute tanh-approximate GELU(x @ weight.T + bias). Shapes (M, K, N) give
FP16 x [M,K], weight [N,K], bias [N]. The reference rounds the matrix product
to FP16 before adding the bias and computes GELU in FP32. Return FP16 [M,N].
Serve both decode-sized and larger batches. Weight packing must be included in the call.

Edit only main.py. You may use PyTorch, custom kernels or target-specific dispatch. Keep the signature of `main.run`. Use HARDWARE_CONTEXT.json to choose the implementation.
All tensor inputs are on the target accelerator. Do not modify inputs or retain data, results or workspaces across calls.
Return eager tensors on the same device, with the specified shape and dtype. No CPU offloading or deferred work.

Public cases: `[(1, 1024, 2048), (32, 2048, 4096), (256, 1024, 3072)]`. Hidden shapes, data and seeds vary. Use `ibench-dev-eval --mode test`
for correctness and `--mode bench` or `--mode profile` for per-case timings.
All cases must pass. Integer outputs must be exact. Floating outputs require elementwise
atol 0.003, rtol 0.01 and relative L2 error <= 0.005.
Maximize geometric mean speedup over the starter across shapes. Timings cover the full call,
including host dispatch and device synchronization. Report your measurements and hardware choices.
