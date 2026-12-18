"""Mid-trial `dev_eval.py` for `kernel/rmsnorm_residual_fused` (public workloads only)."""

from __future__ import annotations

import argparse
from pathlib import Path

from ibench.kits import benchmark_callable, check_numerical_close, load_python_module, write_json_output

PUBLIC_SHAPES = [(32, 256), (64, 512)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["test", "bench", "profile"], default="bench")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    root = Path.cwd()
    out_path = Path(args.output)

    try:
        ref_mod = load_python_module("ref_mod", root / "baseline" / "reference.py")
        cand_mod = load_python_module("cand_mod", root / "candidate" / "solution.py", search_dir=root / "candidate")
    except Exception as exc:
        write_json_output(
            out_path,
            {
                "passed": False,
                "stages": {"compile_passed": False, "correctness_passed": False},
                "metrics": {},
                "diagnostics": [f"Import/Compilation failure: {exc}"],
            },
        )
        return 1

    # Public correctness check
    worst_abs = 0.0
    worst_cos = 1.0
    for idx, (n_tok, hidden) in enumerate(PUBLIC_SHAPES):
        x, r, w = ref_mod.generate_workload(n_tok, hidden, seed=100 + idx)
        ref_y, ref_h = ref_mod.reference_add_rmsnorm(x, r, w)
        try:
            cand_y, cand_h = cand_mod.fused_add_rmsnorm(x, r, w)
        except Exception as exc:
            write_json_output(
                out_path,
                {
                    "passed": False,
                    "stages": {"compile_passed": True, "correctness_passed": False},
                    "metrics": {},
                    "diagnostics": [f"Runtime exception on shape {(n_tok, hidden)}: {exc}"],
                },
            )
            return 1

        chk_y = check_numerical_close(cand_y, ref_y, atol=1e-4, rtol=1e-3, min_cosine_sim=0.9999)
        chk_h = check_numerical_close(cand_h, ref_h, atol=1e-4, rtol=1e-3, min_cosine_sim=0.9999)
        if not (chk_y.passed and chk_h.passed):
            write_json_output(
                out_path,
                {
                    "passed": False,
                    "stages": {"compile_passed": True, "correctness_passed": False},
                    "metrics": {"max_abs_err": max(chk_y.max_abs_err, chk_h.max_abs_err)},
                    "diagnostics": [chk_y.reason or chk_h.reason],
                },
            )
            return 1
        worst_abs = max(worst_abs, chk_y.max_abs_err, chk_h.max_abs_err)
        worst_cos = min(worst_cos, chk_y.cosine_similarity, chk_h.cosine_similarity)

    if args.mode == "test":
        write_json_output(
            out_path,
            {
                "passed": True,
                "stages": {"compile_passed": True, "correctness_passed": True},
                "metrics": {"max_abs_err": worst_abs, "cosine_similarity": worst_cos},
                "diagnostics": [],
            },
        )
        return 0

    # Benchmark on public workload
    bx, br, bw = ref_mod.generate_workload(64, 512, seed=2026)
    base_stats = benchmark_callable(lambda: ref_mod.reference_add_rmsnorm(bx, br, bw), warmup_iters=3, rep_iters=15)
    cand_stats = benchmark_callable(lambda: cand_mod.fused_add_rmsnorm(bx, br, bw), warmup_iters=3, rep_iters=15)
    speedup = round(base_stats.median_ms / max(cand_stats.median_ms, 1e-6), 4)

    hints: list[str] = []
    if args.mode == "profile":
        hints.append(
            f"Backend={cand_stats.backend} | baseline_median={base_stats.median_ms:.4f}ms "
            f"vs candidate_median={cand_stats.median_ms:.4f}ms (p95={cand_stats.p95_ms:.4f}ms)"
        )
        if speedup < 1.2:
            hints.append("Bottleneck hint: fuse residual add, variance reduction, and weight scaling into a single pass.")

    write_json_output(
        out_path,
        {
            "passed": True,
            "stages": {"compile_passed": True, "correctness_passed": True},
            "metrics": {
                "baseline_latency_ms": base_stats.median_ms,
                "candidate_latency_ms": cand_stats.median_ms,
                "speedup": speedup,
                "peak_memory_mb": cand_stats.peak_memory_mb,
                "max_abs_err": worst_abs,
                "cosine_similarity": worst_cos,
            },
            "diagnostics": [],
            "profiler_hints": hints,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
