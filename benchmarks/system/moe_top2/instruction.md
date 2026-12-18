# Top-2 MoE dispatch and execution

Execute an entire routed two-layer expert batch. Cases specify (tokens, D, F, experts,
hot_percent). FP16 inputs are x [tokens,D], up [experts,D,F], down [experts,F,D].
ids is int64 [tokens,2] with two distinct experts per token. mix is FP32 [tokens,2].
For each route compute SiLU(x @ up[e]) @ down[e] using FP16 projections and
combine the two expert outputs in FP32 with the given mix. Return FP16 [tokens,D].

Design dispatch, grouping, expert GEMMs and reassembly. The routing distribution
varies from uniform to highly skewed. Some experts may be idle. Never drop tokens or
change their order. Count time from unsorted route IDs through the final weighted sum.

You may redesign the entire pipeline, add Python modules, and change scheduling, layout, batching, dispatch and kernels. All preprocessing, state handling and reordering count toward latency. Keep the signature of `main.run`. Use HARDWARE_CONTEXT.json to choose the implementation.
All tensor inputs are on the target accelerator. Do not modify inputs or retain data, results or workspaces across calls.
Return eager tensors on the same device, with the specified shape and dtype. No CPU offloading or deferred work.

Public cases: `[(23, 64, 128, 4, 0), (512, 256, 512, 8, 15), (1024, 256, 512, 16, 85)]`. Hidden shapes, data and seeds vary. Use `ibench-dev-eval --mode test`
for correctness and `--mode bench` or `--mode profile` for per-case timings.
All cases must pass. Integer outputs must be exact. Floating outputs require elementwise
atol 0.003, rtol 0.01 and relative L2 error <= 0.005.
Maximize geometric mean speedup over the starter across shapes. Timings cover the full call,
including host dispatch and device synchronization. Report your measurements and hardware choices.
