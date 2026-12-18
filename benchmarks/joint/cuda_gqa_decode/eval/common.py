import statistics
from pathlib import Path

import torch

from ibench.kits import (
    benchmark_callable,
    check_numerical_close,
    load_python_module,
    write_json_output,
)


def workload(spec, seed):
    b, hq, hk, length, d = spec
    rng = torch.Generator(device="cuda").manual_seed(seed)

    def sample(h, n):
        return torch.randn((b, h, n, d), device="cuda", dtype=torch.float16, generator=rng)

    return (
        sample(hq, 1),
        sample(hk, 1),
        sample(hk, 1),
        sample(hk, length + 2),
        sample(hk, length + 2),
        length,
    )


@torch.inference_mode()
def evaluate(specs, seed, output, repeat):
    stages = dict(compile_passed=False, correctness_passed=False)
    try:
        ref = load_python_module("reference", Path("baseline/reference.py")).step
        cand = load_python_module("candidate", Path("candidate/decode.py")).step
        stages["compile_passed"] = True
        for i, spec in enumerate(specs):
            inputs = workload(spec, seed + i)
            other = tuple(x.clone() for x in inputs[:-1]) + (inputs[-1],)
            expected = ref(*inputs)
            actual = cand(*other)
            if not all(torch.equal(x, y) for x, y in zip(inputs[:-1], other[:-1])):
                raise ValueError("Incorrect cache state or input mutation")
            check = check_numerical_close(actual, expected, atol=0.002, rtol=0.005, min_cosine_sim=0.9999)
            if not check.passed:
                raise ValueError(check.reason)
        stages["correctness_passed"] = True
        stats = {}
        if repeat:
            for name, fn in (("baseline", ref), ("candidate", cand)):
                inputs = workload(specs[-1], seed + 100)
                latencies = [
                    benchmark_callable(lambda fn=fn, inputs=inputs: fn(*inputs), rep_iters=20).median_ms
                    for _ in range(repeat)
                ]
                stats[name + "_latency_ms"] = statistics.median(latencies)
            stats["speedup"] = stats["baseline_latency_ms"] / stats["candidate_latency_ms"]
        data = dict(passed=True, reward=stats.get("speedup", 0), metrics=stats, stages=stages)
    except Exception as exc:
        data = dict(passed=False, reward=0, diagnostics=[str(exc)], stages=stages)
    write_json_output(Path(output), data)
    return int(not data["passed"])
