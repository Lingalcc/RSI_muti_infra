"""Authoritative post-trial isolated Verifier (`verify.py`) with held-out shapes and seeds."""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path

from ibench.kits import benchmark_callable, check_numerical_close, load_python_module, write_json_output

# Held-out unaligned & larger shapes never visible to the Agent during dev-eval
PRIVATE_SHAPES = [(17, 127), (64, 512), (96, 768)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=3)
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
                "reward": 0.0,
                "stages": {"compile_passed": False, "correctness_passed": False},
                "metrics": {},
                "diagnostics": [f"Verifier import error: {exc}"],
            },
        )
        return 1

    worst_abs = 0.0
    worst_cos = 1.0
    for idx, (n_tok, hidden) in enumerate(PRIVATE_SHAPES):
        x, r, w = ref_mod.generate_workload(n_tok, hidden, seed=9901 + idx * 37)
        ref_y, ref_h = ref_mod.reference_add_rmsnorm(x, r, w)
        try:
            cand_y, cand_h = cand_mod.fused_add_rmsnorm(x, r, w)
        except Exception as exc:
            write_json_output(
                out_path,
                {
                    "passed": False,
                    "reward": 0.0,
                    "stages": {"compile_passed": True, "correctness_passed": False},
                    "metrics": {},
                    "diagnostics": [f"Verifier runtime crash on hidden shape {(n_tok, hidden)}: {exc}"],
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
                    "reward": 0.0,
                    "stages": {"compile_passed": True, "correctness_passed": False},
                    "metrics": {"max_abs_err": max(chk_y.max_abs_err, chk_h.max_abs_err)},
                    "diagnostics": [f"Hidden shape {(n_tok, hidden)} failed: {chk_y.reason or chk_h.reason}"],
                },
            )
            return 1
        worst_abs = max(worst_abs, chk_y.max_abs_err, chk_h.max_abs_err)
        worst_cos = min(worst_cos, chk_y.cosine_similarity, chk_h.cosine_similarity)

    bx, br, bw = ref_mod.generate_workload(96, 768, seed=77777)
    base_medians: list[float] = []
    cand_medians: list[float] = []
    peak_mem = 0.0
    for _ in range(max(1, args.repeat)):
        b_stat = benchmark_callable(lambda: ref_mod.reference_add_rmsnorm(bx, br, bw), warmup_iters=3, rep_iters=15)
        c_stat = benchmark_callable(lambda: cand_mod.fused_add_rmsnorm(bx, br, bw), warmup_iters=3, rep_iters=15)
        base_medians.append(b_stat.median_ms)
        cand_medians.append(c_stat.median_ms)
        peak_mem = max(peak_mem, c_stat.peak_memory_mb)

    base_ms = round(statistics.median(base_medians), 5)
    cand_ms = round(statistics.median(cand_medians), 5)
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
                "peak_memory_mb": peak_mem,
                "max_abs_err": worst_abs,
                "quality_score": worst_cos,
            },
            "diagnostics": [],
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
