"""Authoritative post-trial isolated Verifier (`verify.py`) for `joint/mini_decode_pipeline`."""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path

from ibench.kits import benchmark_callable, check_numerical_close, load_python_module, write_json_output


def _run_pipeline(engine_cls, steps, n_q, n_kv, d):
    eng = engine_cls(n_q, n_kv, d, len(steps) + 4)
    return [eng.step(q, k, v) for q, k, v in steps]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=3)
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
                "reward": 0.0,
                "stages": {"compile_passed": False, "correctness_passed": False},
                "metrics": {},
                "diagnostics": [f"Verifier import error: {exc}"],
            },
        )
        return 1

    # Held-out larger GQA ratio (12 Q heads, 3 KV heads -> group_size=4, 36 decode steps)
    n_steps, n_q, n_kv, d = 36, 12, 3, 64
    steps = ref_mod.generate_decode_workload(n_steps, n_q, n_kv, d, seed=55551)
    ref_out = _run_pipeline(ref_mod.ReferenceDecodeEngine, steps, n_q, n_kv, d)
    try:
        cand_out = _run_pipeline(cand_mod.DecodeEngine, steps, n_q, n_kv, d)
    except Exception as exc:
        write_json_output(
            out_path,
            {
                "passed": False,
                "reward": 0.0,
                "stages": {"compile_passed": True, "correctness_passed": False},
                "metrics": {},
                "diagnostics": [f"Verifier crash on hidden GQA config: {exc}"],
            },
        )
        return 1

    chk = check_numerical_close(cand_out, ref_out, atol=1e-5, rtol=1e-4, min_cosine_sim=0.99999)
    if not chk.passed:
        write_json_output(
            out_path,
            {
                "passed": False,
                "reward": 0.0,
                "stages": {"compile_passed": True, "correctness_passed": False},
                "metrics": {"max_abs_err": chk.max_abs_err},
                "diagnostics": [f"Hidden GQA config verification failed: {chk.reason}"],
            },
        )
        return 1

    b_meds, c_meds = [], []
    for _ in range(max(1, args.repeat)):
        b_s = benchmark_callable(
            lambda: _run_pipeline(ref_mod.ReferenceDecodeEngine, steps, n_q, n_kv, d), warmup_iters=2, rep_iters=8
        )
        c_s = benchmark_callable(
            lambda: _run_pipeline(cand_mod.DecodeEngine, steps, n_q, n_kv, d), warmup_iters=2, rep_iters=8
        )
        b_meds.append(b_s.median_ms)
        c_meds.append(c_s.median_ms)

    base_ms = round(statistics.median(b_meds), 5)
    cand_ms = round(statistics.median(c_meds), 5)
    speedup = round(base_ms / max(cand_ms, 1e-6), 4)

    write_json_output(
        out_path,
        {
            "passed": True,
            "reward": speedup,
            "stages": {"compile_passed": True, "correctness_passed": True, "constraints_passed": True},
            "metrics": {
                "baseline_latency_ms": base_ms,
                "candidate_latency_ms": cand_ms,
                "speedup": speedup,
                "quality_score": chk.cosine_similarity,
                "max_abs_err": chk.max_abs_err,
            },
            "diagnostics": [],
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
