"""Read-only task interface contract. DO NOT MODIFY THIS FILE."""

from typing import Any

EPS_DEFAULT: float = 1e-6


def check_contract(fn: Any) -> bool:
    return callable(fn)
