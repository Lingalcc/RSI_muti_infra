# Multi-step decoding with evolving KV state

Accelerate a sequence of dependent decode steps. Cases specify (B, H, prefix, steps, D).
prefix_k and prefix_v are FP16 [B,H,prefix,D]. q, k, v are FP16 [B,H,steps,D].
At step t append k[t], v[t], then attend over the entire updated history.
The query is q[t] at t=0, and q[t] + 0.125 * previous_output thereafter (FP16).
Use scaled dot product attention with scale D**-0.5. Return a tuple of FP16 tensors
(outputs, final_k, final_v) with all steps stacked like q and both complete caches
[B,H,prefix+steps,D]. Preserve order, never see future tokens, and leave inputs unchanged.

You control cache allocation and layout, attention implementation, intermediate precision
and execution scheduling. All initialization, state transitions and final materialization count.
Throughput counts B * steps. The prefix may be empty.

You may redesign the entire pipeline, add Python modules, and change scheduling, layout, batching, dispatch and kernels. All preprocessing, state handling and reordering count toward latency. Keep the signature of `main.run`. Use HARDWARE_CONTEXT.json to choose the implementation.
All tensor inputs are on the target accelerator. Do not modify inputs or retain data, results or workspaces across calls.
Return eager tensors on the same device, with the specified shape and dtype. No CPU offloading or deferred work.

Public cases: `[(1, 2, 0, 3, 32), (4, 8, 512, 8, 64), (2, 8, 2048, 5, 64)]`. Hidden shapes, data and seeds vary. Use `ibench-dev-eval --mode test`
for correctness and `--mode bench` or `--mode profile` for per-case timings.
All cases must pass. Integer outputs must be exact. Floating outputs require elementwise
atol 0.003, rtol 0.01 and relative L2 error <= 0.005.
Maximize geometric mean speedup over the starter across shapes. Timings cover the full call,
including host dispatch and device synchronization. Report your measurements and hardware choices.
