"""Mid-trial `dev_eval.py` for `kv_cache/paged_kv_int8_quant`."""

from __future__ import annotations

import argparse
from pathlib import Path

from ibench.kits import benchmark_callable, check_numerical_close, load_python_module, write_json_output

MAX_MEM_RATIO = 0.35


def _run_sequence(cache_cls, prefill_k, prefill_v, decode_items):
    cache = cache_cls(len(prefill_k[0]))
    cache.append_tokens(prefill_k, prefill_v)
    outputs = []
    for q, kn, vn in decode_items:
        cache.append_tokens([kn], [vn])
        outputs.append(cache.decode_attention(q))
    return outputs, cache.storage_bytes()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["test", "bench", "profile"], default="bench")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    root = Path.cwd()
    out_path = Path(args.output)

    try:
        ref_mod = load_python_module("ref_kv", root / "baseline" / "reference.py")
        cand_mod = load_python_module("cand_kv", root / "candidate" / "kv_cache.py", search_dir=root / "candidate")
    except Exception as exc:
        write_json_output(
            out_path,
            {
                "passed": False,
                "stages": {"compile_passed": False, "correctness_passed": False, "constraints_passed": False},
                "metrics": {},
                "diagnostics": [f"Import error: {exc}"],
            },
        )
        return 1

    pk, pv, dec = ref_mod.generate_kv_trace(prefill_len=96, decode_steps=24, head_dim=64, seed=42)
    ref_outs, ref_bytes = _run_sequence(ref_mod.ReferenceFP32KVCache, pk, pv, dec)
    try:
        cand_outs, cand_bytes = _run_sequence(cand_mod.QuantizedKVCache, pk, pv, dec)
    except Exception as exc:
        write_json_output(
            out_path,
            {
                "passed": False,
                "stages": {"compile_passed": True, "correctness_passed": False, "constraints_passed": False},
                "metrics": {},
                "diagnostics": [f"Runtime error: {exc}"],
            },
        )
        return 1

    chk = check_numerical_close(cand_outs, ref_outs, atol=0.025, rtol=0.05, min_cosine_sim=0.999)
    mem_ratio = round(cand_bytes / max(ref_bytes, 1), 4)
    mem_ok = 0.05 <= mem_ratio <= MAX_MEM_RATIO

    diagnostics: list[str] = []
    if not chk.passed:
        diagnostics.append(f"Quality gate failed: {chk.reason}")
    if not mem_ok:
        diagnostics.append(f"Memory compression ratio {mem_ratio:.4f} violates requirement <= {MAX_MEM_RATIO}")

    if not (chk.passed and mem_ok) or args.mode == "test":
        write_json_output(
            out_path,
            {
                "passed": chk.passed and mem_ok,
                "stages": {
                    "compile_passed": True,
                    "correctness_passed": chk.passed,
                    "constraints_passed": mem_ok,
                },
                "metrics": {
                    "kv_memory_ratio": mem_ratio,
                    "max_abs_err": chk.max_abs_err,
                    "cosine_similarity": chk.cosine_similarity,
                },
                "diagnostics": diagnostics,
            },
        )
        return 0 if (chk.passed and mem_ok) else 1

    ref_prefilled = ref_mod.ReferenceFP32KVCache(len(pk[0]))
    ref_prefilled.append_tokens(pk, pv)
    for _, kn, vn in dec:
        ref_prefilled.append_tokens([kn], [vn])

    cand_prefilled = cand_mod.QuantizedKVCache(len(pk[0]))
    cand_prefilled.append_tokens(pk, pv)
    for _, kn, vn in dec:
        cand_prefilled.append_tokens([kn], [vn])

    queries = [q for q, _, _ in dec]
    base_stats = benchmark_callable(
        lambda: [ref_prefilled.decode_attention(q) for q in queries], warmup_iters=2, rep_iters=10
    )
    cand_stats = benchmark_callable(
        lambda: [cand_prefilled.decode_attention(q) for q in queries], warmup_iters=2, rep_iters=10
    )
    speedup = round(base_stats.median_ms / max(cand_stats.median_ms, 1e-6), 4)

    hints = []
    if args.mode == "profile":
        hints.append(
            f"KV compression ratio={mem_ratio:.3f}x | decode_trace_median={cand_stats.median_ms:.3f}ms "
            f"(baseline={base_stats.median_ms:.3f}ms, speedup={speedup:.3f}x)"
        )

    write_json_output(
        out_path,
        {
            "passed": True,
            "stages": {"compile_passed": True, "correctness_passed": True, "constraints_passed": True},
            "metrics": {
                "baseline_latency_ms": base_stats.median_ms,
                "candidate_latency_ms": cand_stats.median_ms,
                "speedup": speedup,
                "kv_memory_ratio": mem_ratio,
                "cosine_similarity": chk.cosine_similarity,
                "max_abs_err": chk.max_abs_err,
            },
            "diagnostics": [],
            "profiler_hints": hints,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
