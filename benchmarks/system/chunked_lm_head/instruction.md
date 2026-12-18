# Memory-bounded LM head and token scoring

Maximize token-scoring throughput under a 64 MiB extra peak allocation limit.
Given FP16 hidden [tokens,D], weight [vocab,D] and int64 labels [tokens], return
FP32 negative log likelihood [tokens] for all labels. Reference logits are
FP16 hidden @ weight.T and normalized in FP32. Cases list (tokens,D,vocab).

Choose your own chunk size, reduction algorithm, fusion and scheduling. Large batches
make full logits expensive. The limit includes returned outputs and temporary tensors,
measured above input residency with the device PyTorch allocator, including the first call.
Use only allocator-tracked device storage. No CPU spills, preallocated global buffers
or external allocators. All vocabulary items must contribute to normalization.

You may redesign the entire pipeline, add Python modules, and change scheduling, layout, batching, dispatch and kernels. All preprocessing, state handling and reordering count toward latency. Keep the signature of `main.run`. Use HARDWARE_CONTEXT.json to choose the implementation.
All tensor inputs are on the target accelerator. Do not modify inputs or retain data, results or workspaces across calls.
Return eager tensors on the same device, with the specified shape and dtype. No CPU offloading or deferred work.

Public cases: `[(11, 64, 256), (384, 512, 8192), (1024, 512, 32768)]`. Hidden shapes, data and seeds vary. Use `ibench-dev-eval --mode test`
for correctness and `--mode bench` or `--mode profile` for per-case timings.
All cases must pass. Integer outputs must be exact. Floating outputs require elementwise
atol 0.003, rtol 0.01 and relative L2 error <= 0.005.
Maximize geometric mean speedup over the starter across shapes. Timings cover the full call,
including host dispatch and device synchronization. Report your measurements and hardware choices.
