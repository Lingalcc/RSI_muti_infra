# Ragged causal prefill engine

Process a heterogeneous batch of prompts. q, k, v are packed FP16 [sum(lengths), H, D].
lengths is an immutable Python tuple giving the prompt boundaries in arrival order.
For every prompt and head compute causal softmax(Q K.T / sqrt(D)) V, attending to
the current and all earlier tokens of that prompt only. Return the packed FP16 output
in the original order. Cases list (H, D, lengths). Throughput counts all input tokens.

Design your own scheduler, length buckets, tiling, attention backend and packing scheme.
Expect uniform batches, a long prompt among short requests, and mixed tail lengths.

You may redesign the entire pipeline, add Python modules, and change scheduling, layout, batching, dispatch and kernels. All preprocessing, state handling and reordering count toward latency. Keep the signature of `main.run`. Use HARDWARE_CONTEXT.json to choose the implementation.
All tensor inputs are on the target accelerator. Do not modify inputs or retain data, results or workspaces across calls.
Return eager tensors on the same device, with the specified shape and dtype. No CPU offloading or deferred work.

Public cases: `[(2, 32, (7, 13, 2)), (4, 64, (128, 128, 128, 128, 128, 128, 128, 128)), (4, 64, (19, 37, 1024, 64, 12))]`. Hidden shapes, data and seeds vary. Use `ibench-dev-eval --mode test`
for correctness and `--mode bench` or `--mode profile` for per-case timings.
All cases must pass. Integer outputs must be exact. Floating outputs require elementwise
atol 0.003, rtol 0.01 and relative L2 error <= 0.005.
Maximize geometric mean speedup over the starter across shapes. Timings cover the full call,
including host dispatch and device synchronization. Report your measurements and hardware choices.
