"""Oracle optimized solution: Triton GPU kernel when available, fused PyTorch op, and single-pass C-speed Python vector math."""

from __future__ import annotations

import math
import operator
import shutil
import os
from itertools import starmap
from typing import Any

from interface import EPS_DEFAULT

_TRITON_KERNEL = None
try:
    import torch
    import triton
    import triton.language as tl

    @triton.jit
    def _add_rmsnorm_fwd_kernel(
        X_ptr, R_ptr, W_ptr, Y_ptr, H_ptr,
        stride_row, N_COLS, eps,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < N_COLS
        x = tl.load(X_ptr + row * stride_row + cols, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(R_ptr + row * stride_row + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        h = (x + r).to(X_ptr.dtype.element_ty).to(tl.float32)
        tl.store(H_ptr + row * stride_row + cols, h, mask=mask)
        var = tl.sum(h * h, axis=0) / N_COLS
        rstd = tl.rsqrt(var + eps)
        y = (h * rstd).to(X_ptr.dtype.element_ty).to(tl.float32) * w
        tl.store(Y_ptr + row * stride_row + cols, y, mask=mask)

    if shutil.which(os.getenv("CC", "cc")) or shutil.which("clang") or shutil.which("gcc"):
        _TRITON_KERNEL = _add_rmsnorm_fwd_kernel
except Exception:
    pass


def fused_add_rmsnorm(x: Any, residual: Any, weight: Any, eps: float = EPS_DEFAULT) -> tuple[Any, Any]:
    try:
        import torch
        if isinstance(x, torch.Tensor):
            if _TRITON_KERNEL is not None and x.is_cuda and x.is_contiguous():
                import triton
                n_rows, n_cols = x.shape
                block_size = triton.next_power_of_2(n_cols)
                if block_size <= 8192:
                    h = torch.empty_like(x)
                    y = torch.empty_like(x)
                    _TRITON_KERNEL[(n_rows,)](
                        x, residual, weight, y, h,
                        x.stride(0), n_cols, eps,
                        BLOCK_SIZE=block_size,
                    )
                    return y, h
            h = torch.add(x, residual)
            hf = h.float()
            rstd = torch.rsqrt(hf.square().mean(dim=-1, keepdim=True) + eps)
            return (hf * rstd).to(x.dtype).mul_(weight), h
    except ImportError:
        pass

    # Fused C-iterator single-pass CPU vector optimization (eliminates intermediate sq_rows & repeated float casts)
    inv_hidden = 1.0 / len(weight)
    add_op = operator.add
    mul_op = operator.mul
    sqrt_fn = math.sqrt
    w_local = weight

    h_out: list[list[float]] = []
    y_out: list[list[float]] = []
    h_append = h_out.append
    y_append = y_out.append

    for x_row, r_row in zip(x, residual):
        h_row = list(map(add_op, x_row, r_row))
        h_append(h_row)
        inv_rms = 1.0 / sqrt_fn(sum(map(mul_op, h_row, h_row)) * inv_hidden + eps)
        scaled_w = [wj * inv_rms for wj in w_local]
        y_append(list(map(mul_op, h_row, scaled_w)))

    return y_out, h_out
