# Task: Fused Residual Add + RMSNorm (`kernel/rmsnorm_residual_fused`)

## Objective
Optimize `fused_add_rmsnorm(x, residual, weight, eps)` in `solution.py`.

Given 2D activation batch `x` of shape `[num_tokens, hidden_size]`, `residual` of shape `[num_tokens, hidden_size]`, and 1D norm scale `weight` of shape `[hidden_size]`:
1. Compute updated hidden state: `h = x + residual`
2. Compute RMS-normalized output:
   `rms = sqrt(mean(h^2, dim=-1, keepdim=True) + eps)`
   `y = (h / rms) * weight`
3. Return `(y, h)`.

## Rules & Constraints
- **Editable files**: `solution.py` (and optional custom kernels under `kernels/`). Do **NOT** modify `interface.py`.
- Inputs may be `torch.Tensor` (on GPU/NPU when PyTorch is present on the target node) or standard nested Python float lists `[num_tokens][hidden_size]` (on pure-Python CPU targets). Preserve the input container type in the returned `(y, h)`.
- Numerical tolerance: `atol <= 1e-4`, `rtol <= 1e-3`, `cosine_similarity >= 0.9999`.
- Use `ibench-dev-eval --mode test|bench|profile` to compile, check accuracy, and measure speedup on the target hardware.
