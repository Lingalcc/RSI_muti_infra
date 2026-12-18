"""Cross-hardware timing & memory helper (NVIDIA CUDA, MetaX MACA, Huawei Ascend NPU, CPU fallback)."""

from __future__ import annotations

import os
import statistics
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable


@dataclass
class BenchmarkStats:
    backend: str  # "cuda_or_maca" | "ascend_npu" | "cpu"
    median_ms: float
    mean_ms: float
    p95_ms: float
    min_ms: float
    peak_memory_mb: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_active_backend() -> str:
    """Auto-detect available accelerator backend inside the target sandbox."""
    platform = os.getenv("IBENCH_PLATFORM")
    if platform == "cpu_mock":
        return "cpu"
    if platform == "ascend":
        import torch
        import torch_npu  # noqa: F401

        if not torch.npu.is_available():
            raise RuntimeError("Ascend NPU unavailable")
        return "ascend_npu"
    if platform == "metax":
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("MetaX accelerator unavailable")
        return "cuda_or_maca"
    if platform == "nvidia":
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("Cannot benchmark NVIDIA workload without CUDA")
        return "cuda"
    try:
        import torch

        try:
            import torch_npu  # noqa: F401

            if hasattr(torch, "npu") and torch.npu.is_available():
                return "ascend_npu"
        except Exception:
            pass
        if torch.cuda.is_available():
            return "cuda_or_maca"
    except Exception:
        pass
    return "cpu"


def benchmark_callable(
    fn: Callable[[], Any],
    warmup_iters: int = 5,
    rep_iters: int = 25,
    flush_l2: bool = True,
) -> BenchmarkStats:
    """Time `fn` using native hardware Events + L2 cache flush when on GPU/NPU, or high-res CPU timer."""
    backend = detect_active_backend()
    samples_ms: list[float] = []
    peak_mem_mb = 0.0

    if backend == "ascend_npu":
        import torch

        l2_buf = torch.empty((16 * 1024 * 1024,), dtype=torch.int32, device="npu") if flush_l2 else None
        torch.npu.reset_peak_memory_stats()
        for _ in range(warmup_iters):
            fn()
        torch.npu.synchronize()

        for _ in range(rep_iters):
            if l2_buf is not None:
                l2_buf.zero_()
                torch.npu.synchronize()
            start_ev = torch.npu.Event(enable_timing=True)
            end_ev = torch.npu.Event(enable_timing=True)
            start_ev.record()
            fn()
            end_ev.record()
            torch.npu.synchronize()
            samples_ms.append(float(start_ev.elapsed_time(end_ev)))
        peak_mem_mb = float(torch.npu.max_memory_allocated()) / (1024.0 * 1024.0)

    elif backend in {"cuda", "cuda_or_maca"}:
        import torch

        l2_buf = torch.empty((16 * 1024 * 1024,), dtype=torch.int32, device="cuda") if flush_l2 else None
        allocated = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        for _ in range(warmup_iters):
            fn()
        torch.cuda.synchronize()

        for _ in range(rep_iters):
            if l2_buf is not None:
                l2_buf.zero_()
                torch.cuda.synchronize()
            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            start_ev.record()
            fn()
            end_ev.record()
            torch.cuda.synchronize()
            samples_ms.append(float(start_ev.elapsed_time(end_ev)))
        peak_mem_mb = float(torch.cuda.max_memory_allocated() - allocated) / (1024.0 * 1024.0)

    else:
        for _ in range(warmup_iters):
            fn()
        for _ in range(rep_iters):
            t0 = time.perf_counter()
            fn()
            samples_ms.append((time.perf_counter() - t0) * 1000.0)

    sorted_s = sorted(samples_ms)
    p95_idx = min(len(sorted_s) - 1, int(0.95 * (len(sorted_s) - 1)))
    return BenchmarkStats(
        backend=backend,
        median_ms=round(statistics.median(sorted_s), 5),
        mean_ms=round(statistics.fmean(sorted_s), 5),
        p95_ms=round(sorted_s[p95_idx], 5),
        min_ms=round(sorted_s[0], 5),
        peak_memory_mb=round(peak_mem_mb, 3),
    )
