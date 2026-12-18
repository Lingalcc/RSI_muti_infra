"""Authoritative post-trial Verifier (`verify.py`) for `kv_cache/paged_kv_int8_quant`."""

from __future__ import annotations

import argparse
import statistics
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
    ap.add_argument("--repeat", type=int, default=3)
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
                "reward": 0.0,
                "stages": {"compile_passed": False, "correctness_passed": False, "constraints_passed": False},
                "metrics": {},
                "diagnostics": [f"Verifier import error: {exc}"],
            },
        )
        return 1

    # Held-out long context & head_dim=128 trace
    pk, pv, dec = ref_mod.generate_kv_trace(prefill_len=160, decode_steps=32, head_dim=128, seed=88881)
    ref_outs, ref_bytes = _run_sequence(ref_mod.ReferenceFP32KVCache, pk, pv, dec)
    try:
        cand_outs, cand_bytes = _run_sequence(cand_mod.QuantizedKVCache, pk, pv, dec)
    except Exception as exc:
        write_json_output(
            out_path,
            {
                "passed": False,
                "reward": 0.0,
                "stages": {"compile_passed": True, "correctness_passed": False, "constraints_passed": False},
                "metrics": {},
                "diagnostics": [f"Verifier runtime crash: {exc}"],
            },
        )
        return 1

    chk = check_numerical_close(cand_outs, ref_outs, atol=0.025, rtol=0.05, min_cosine_sim=0.999)
    mem_ratio = round(cand_bytes / max(ref_bytes, 1), 4)
    mem_ok = 0.05 <= mem_ratio <= MAX_MEM_RATIO

    if not (chk.passed and mem_ok):
        diags = []
        if not chk.passed:
            diags.append(f"Hidden trace quality gate failed: {chk.reason}")
        if not mem_ok:
            diags.append(f"Memory compression ratio {mem_ratio:.4f} violates <= {MAX_MEM_RATIO}")
        write_json_output(
            out_path,
            {
                "passed": False,
                "reward": 0.0,
                "stages": {"compile_passed": True, "correctness_passed": chk.passed, "constraints_passed": mem_ok},
                "metrics": {"kv_memory_ratio": mem_ratio, "quality_score": chk.cosine_similarity},
                "diagnostics": diags,
            },
        )
        return 1

    ref_prefilled = ref_mod.ReferenceFP32KVCache(len(pk[0]))
    ref_prefilled.append_tokens(pk, pv)
    for _, kn, vn in dec:
        ref_prefilled.append_tokens([kn], [vn])

    cand_prefilled = cand_mod.QuantizedKVCache(len(pk[0]))
    cand_prefilled.append_tokens(pk, pv)
    for _, kn, vn in dec:
        cand_prefilled.append_tokens([kn], [vn])

    queries = [q for q, _, _ in dec]
    b_meds, c_meds = [], []
    for _ in range(max(1, args.repeat)):
        b_s = benchmark_callable(
            lambda: [ref_prefilled.decode_attention(q) for q in queries], warmup_iters=2, rep_iters=8
        )
        c_s = benchmark_callable(
            lambda: [cand_prefilled.decode_attention(q) for q in queries], warmup_iters=2, rep_iters=8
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
                "kv_memory_ratio": mem_ratio,
                "quality_score": chk.cosine_similarity,
                "max_abs_err": chk.max_abs_err,
            },
            "diagnostics": [],
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
