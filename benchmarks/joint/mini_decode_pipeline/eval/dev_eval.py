"""Mid-trial `dev_eval.py` for `joint/mini_decode_pipeline`."""

from __future__ import annotations

import argparse
from pathlib import Path

from ibench.kits import benchmark_callable, check_numerical_close, load_python_module, write_json_output


def _run_pipeline(engine_cls, steps, n_q, n_kv, d):
    eng = engine_cls(n_q, n_kv, d, len(steps) + 4)
    return [eng.step(q, k, v) for q, k, v in steps]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["test", "bench", "profile"], default="bench")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    root = Path.cwd()
    out_path = Path(args.output)

    try:
        ref_mod = load_python_module("ref_joint", root / "baseline" / "reference.py")
        cand_mod = load_python_module(
            "cand_joint", root / "candidate" / "pipeline.py", search_dir=root / "candidate"
        )
    except Exception as exc:
        write_json_output(
            out_path,
            {
                "passed": False,
                "stages": {"compile_passed": False, "correctness_passed": False},
                "metrics": {},
                "diagnostics": [f"Import error: {exc}"],
            },
        )
        return 1

    n_steps, n_q, n_kv, d = 24, 8, 2, 32
    steps = ref_mod.generate_decode_workload(n_steps, n_q, n_kv, d, seed=2026)
    ref_out = _run_pipeline(ref_mod.ReferenceDecodeEngine, steps, n_q, n_kv, d)
    try:
        cand_out = _run_pipeline(cand_mod.DecodeEngine, steps, n_q, n_kv, d)
    except Exception as exc:
        write_json_output(
            out_path,
            {
                "passed": False,
                "stages": {"compile_passed": True, "correctness_passed": False},
                "metrics": {},
                "diagnostics": [f"Runtime error: {exc}"],
            },
        )
        return 1

    chk = check_numerical_close(cand_out, ref_out, atol=1e-5, rtol=1e-4, min_cosine_sim=0.99999)
    if not chk.passed or args.mode == "test":
        write_json_output(
            out_path,
            {
                "passed": chk.passed,
                "stages": {"compile_passed": True, "correctness_passed": chk.passed},
                "metrics": {"max_abs_err": chk.max_abs_err, "cosine_similarity": chk.cosine_similarity},
                "diagnostics": [] if chk.passed else [chk.reason],
            },
        )
        return 0 if chk.passed else 1

    b_stats = benchmark_callable(
        lambda: _run_pipeline(ref_mod.ReferenceDecodeEngine, steps, n_q, n_kv, d), warmup_iters=2, rep_iters=10
    )
    c_stats = benchmark_callable(
        lambda: _run_pipeline(cand_mod.DecodeEngine, steps, n_q, n_kv, d), warmup_iters=2, rep_iters=10
    )
    speedup = round(b_stats.median_ms / max(c_stats.median_ms, 1e-6), 4)

    hints = []
    if args.mode == "profile":
        hints.append(
            f"End-to-end {n_steps}-step GQA decode median={c_stats.median_ms:.3f}ms "
            f"(baseline={b_stats.median_ms:.3f}ms, speedup={speedup:.3f}x)"
        )

    write_json_output(
        out_path,
        {
            "passed": True,
            "stages": {"compile_passed": True, "correctness_passed": True, "constraints_passed": True},
            "metrics": {
                "baseline_latency_ms": b_stats.median_ms,
                "candidate_latency_ms": c_stats.median_ms,
                "speedup": speedup,
                "max_abs_err": chk.max_abs_err,
                "cosine_similarity": chk.cosine_similarity,
            },
            "diagnostics": [],
            "profiler_hints": hints,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
