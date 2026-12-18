"""Layer 3 Domain Evaluation Kits: optional helpers imported inside task `eval/` scripts."""

from ibench.kits.device_timer import BenchmarkStats, benchmark_callable, detect_active_backend
from ibench.kits.numerics import NumericalCheckResult, check_numerical_close
from ibench.kits.protocol import load_python_module, write_json_output

__all__ = [
    "BenchmarkStats",
    "NumericalCheckResult",
    "benchmark_callable",
    "check_numerical_close",
    "detect_active_backend",
    "load_python_module",
    "write_json_output",
]
