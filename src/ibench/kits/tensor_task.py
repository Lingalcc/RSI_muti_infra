"""Worker-side evaluation for stateless tensor functions and complete serving traces."""

import argparse
import os
import statistics
import time
from pathlib import Path

from ibench.kits import detect_active_backend, load_python_module, write_json_output


def check_outputs(actual, expected):
    """Compare every output, including returned cache state. Do reductions on CPU."""
    import torch

    if isinstance(expected, tuple):
        if not isinstance(actual, tuple) or len(actual) != len(expected):
            raise ValueError("Wrong output structure")
        for a, e in zip(actual, expected):
            check_outputs(a, e)
        return
    if (
        not isinstance(actual, torch.Tensor)
        or actual.shape != expected.shape
        or actual.device != expected.device
        or actual.dtype != expected.dtype
    ):
        raise ValueError(f"Expected {expected.shape}, {expected.dtype} on {expected.device}")
    if not expected.is_floating_point():
        if not torch.equal(actual, expected):
            raise ValueError("Integer outputs must match exactly")
        return
    a, e = actual.float().cpu(), expected.float().cpu()
    if not torch.isfinite(a).all() or not torch.allclose(a, e, rtol=0.01, atol=0.003):
        raise ValueError(f"Numerical mismatch, max abs error {(a - e).abs().max().item():.6g}")
    # Relative norm catches near-zero outputs such as long softmax rows.
    if (a - e).norm() > 0.005 * e.norm():
        raise ValueError("Relative L2 error exceeds 0.005")


def aggregate(rows):
    base, cand = (
        statistics.geometric_mean(r[key] for r in rows)
        for key in ("baseline_latency_ms", "candidate_latency_ms")
    )
    return {"baseline_latency_ms": base, "candidate_latency_ms": cand, "speedup": base / cand}


def _invoke(fn, args, accelerator):
    """Synchronized host latency includes layout changes, dispatch and device execution."""
    accelerator.synchronize()
    start_bytes = accelerator.memory_allocated()
    accelerator.reset_peak_memory_stats()
    start = time.perf_counter_ns()
    out = fn(*args)
    accelerator.synchronize()
    ms = (time.perf_counter_ns() - start) / 1e6
    peak = max(0, accelerator.max_memory_allocated() - start_bytes) / 2**20
    return out, ms, peak


class MemoryLimitExceeded(ValueError):
    pass


def evaluate_case(ref, run, shape, seed, device, accelerator, repeats):
    import torch

    latencies = {"baseline": [], "candidate": []}
    cap = getattr(ref, "MAX_TEMP_MIB", None)
    peak = 0
    # Untimed correctness/warm-up, then fresh data per paired measurement.
    for rep in range(3 * repeats + 1):
        args = ref.inputs(shape, torch.Generator().manual_seed(seed + rep), device)
        copy = tuple(x.clone() if isinstance(x, torch.Tensor) else x for x in args)
        outputs = {}
        order = ("baseline", "candidate") if rep % 2 else ("candidate", "baseline")
        for role in order:
            candidate = role == "candidate"
            out, ms, mib = _invoke(run if candidate else ref.run, copy if candidate else args, accelerator)
            outputs[role] = out
            if rep:
                latencies[role].append(ms)
            if candidate:
                peak = max(peak, mib)
                if cap and peak > cap:
                    raise MemoryLimitExceeded(f"Peak {peak:.2f} MiB exceeds {cap} MiB")
        check_outputs(outputs["candidate"], outputs["baseline"])
        if hasattr(ref, "check_invariants"):
            ref.check_invariants(outputs["candidate"], args)
        for original, current in zip(args, copy):
            if isinstance(original, torch.Tensor) and not torch.equal(current, original):
                raise ValueError("Candidate mutated an input")
        del outputs, args, copy, out
    row = {"shape": shape, "peak_memory_mb": peak}
    if repeats:
        base, cand = (statistics.median(vals) for vals in latencies.values())
        row.update(
            baseline_latency_ms=base, candidate_latency_ms=cand, speedup=base / cand, samples_ms=latencies
        )
        if hasattr(ref, "tokens"):
            row["tokens_per_second"] = 1000 * ref.tokens(shape) / cand
    return row


def main(cases, seed, *, verify=False):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    if verify:
        parser.add_argument("--repeat", type=int, required=True)
    else:
        parser.add_argument("--mode", choices=("test", "bench", "profile"), required=True)
    args = parser.parse_args()
    repeats = max(1, args.repeat) if verify else int(args.mode != "test")
    stages = {"compile_passed": False, "correctness_passed": False}
    rows = []
    metrics = {"cases": rows}
    data = {"passed": False, "reward": 0, "metrics": metrics, "stages": stages}
    phase = "environment"
    try:
        import torch

        if os.environ.get("IBENCH_PLATFORM") not in ("nvidia", "metax", "ascend"):
            raise RuntimeError("These tasks require a configured accelerator")
        backend = detect_active_backend()
        device = "npu" if backend == "ascend_npu" else "cuda"
        accelerator = getattr(torch, device)
        name = accelerator.get_device_name(0)
        if os.environ["IBENCH_PLATFORM"] == "metax" and "nvidia" in name.lower():
            raise RuntimeError("Expected a MetaX worker, got " + name)
        metrics.update(actual_backend=backend, device_name=name)
        torch.set_num_threads(2)
        ref = load_python_module("reference", Path("baseline/reference.py"))
        phase = "compile"
        run = load_python_module("candidate", Path("candidate/main.py"), Path("candidate")).run
        stages["compile_passed"] = True
        phase = "correctness"
        with torch.inference_mode():
            for index, shape in enumerate(cases):
                rows.append(evaluate_case(ref, run, shape, seed + 1000 * index, device, accelerator, repeats))
        stages.update(correctness_passed=True, constraints_passed=True)
        metrics["peak_memory_mb"] = max(row["peak_memory_mb"] for row in rows)
        if repeats:
            metrics.update(aggregate(rows))
        if not verify and args.mode == "profile":
            data["profiler_hints"] = [
                f"Slowest relative shape: {min(rows, key=lambda r: r['speedup'])['shape']}"
            ]
        data.update(passed=True, reward=metrics.get("speedup", 0))
    except Exception as exc:
        if phase == "environment":
            data["environment_error"] = True
        if isinstance(exc, MemoryLimitExceeded):
            stages.pop("correctness_passed")
            stages["constraints_passed"] = False
        data["diagnostics"] = [f"{phase}, case {len(rows) + 1}: {type(exc).__name__}: {exc}"]
    write_json_output(args.output, data)
    return int(not data["passed"])
