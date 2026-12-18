"""Numerical accuracy and quality-retention checker (supports PyTorch Tensors and nested Python sequences)."""

from __future__ import annotations

import math
import os
import sys
from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class NumericalCheckResult:
    passed: bool
    max_abs_err: float
    max_rel_err: float
    cosine_similarity: float
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _flatten_floats(obj: Any) -> list[float]:
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(obj, torch.Tensor):
        return obj.detach().float().cpu().reshape(-1).tolist()

    if isinstance(obj, (int, float)):
        return [float(obj)]
    if isinstance(obj, (list, tuple)):
        out: list[float] = []
        for item in obj:
            out.extend(_flatten_floats(item))
        return out
    raise TypeError(f"Unsupported output type for numerical comparison: {type(obj).__name__}")


def check_numerical_close(
    candidate_out: Any,
    reference_out: Any,
    atol: float = 1e-3,
    rtol: float = 1e-2,
    min_cosine_sim: float = 0.999,
) -> NumericalCheckResult:
    """Compare candidate vs reference outputs across abs error, rel error, NaN/Inf, and cosine similarity."""
    try:
        if os.getenv("IBENCH_PLATFORM") == "nvidia":
            import torch
            if not (isinstance(reference_out, torch.Tensor) and reference_out.is_cuda
                    and isinstance(candidate_out, torch.Tensor)
                    and candidate_out.device == reference_out.device
                    and candidate_out.dtype == reference_out.dtype
                    and candidate_out.shape == reference_out.shape):
                return NumericalCheckResult(False, 0, 0, 0, "Expected matching CUDA tensor, shape and dtype")
        cand_vals = _flatten_floats(candidate_out)
        ref_vals = _flatten_floats(reference_out)
    except Exception as exc:
        return NumericalCheckResult(False, float("inf"), float("inf"), 0.0, f"Output conversion error: {exc}")

    if len(cand_vals) != len(ref_vals):
        return NumericalCheckResult(
            False,
            float("inf"),
            float("inf"),
            0.0,
            f"Element count mismatch: candidate={len(cand_vals)} vs reference={len(ref_vals)}",
        )
    if not cand_vals:
        return NumericalCheckResult(True, 0.0, 0.0, 1.0)

    max_abs = 0.0
    max_rel = 0.0
    dot = 0.0
    norm_c = 0.0
    norm_r = 0.0
    violated_idx: int | None = None

    for idx, (c, r) in enumerate(zip(cand_vals, ref_vals)):
        if math.isnan(c) or math.isinf(c):
            return NumericalCheckResult(False, float("inf"), float("inf"), 0.0, f"NaN/Inf detected at flat index {idx}")
        diff = abs(c - r)
        rel = diff / (abs(r) + 1e-8)
        if diff > max_abs:
            max_abs = diff
        if rel > max_rel:
            max_rel = rel
        if violated_idx is None and diff > (atol + rtol * abs(r)):
            violated_idx = idx
        dot += c * r
        norm_c += c * c
        norm_r += r * r

    denom = math.sqrt(norm_c) * math.sqrt(norm_r)
    cos_sim = 1.0 if denom == 0.0 else max(-1.0, min(1.0, dot / denom))

    reasons: list[str] = []
    if violated_idx is not None:
        c_bad, r_bad = cand_vals[violated_idx], ref_vals[violated_idx]
        reasons.append(
            f"Tolerance exceeded at index {violated_idx}: cand={c_bad:.6g}, ref={r_bad:.6g} "
            f"(atol={atol}, rtol={rtol})"
        )
    if cos_sim < min_cosine_sim:
        reasons.append(f"Cosine similarity {cos_sim:.6f} < threshold {min_cosine_sim:.6f}")

    return NumericalCheckResult(
        passed=len(reasons) == 0,
        max_abs_err=round(max_abs, 8),
        max_rel_err=round(max_rel, 8),
        cosine_similarity=round(cos_sim, 8),
        reason="; ".join(reasons),
    )
