"""Helpers for loading candidate/baseline modules cleanly and writing `reward.json` / feedback."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any
from types import ModuleType


def load_python_module(module_alias: str, file_path: Path, search_dir: Path | None = None) -> ModuleType:
    """Dynamically load a Python file under a unique module alias without sys.path pollution."""
    file_path = file_path.resolve()
    if not file_path.is_file():
        raise FileNotFoundError(f"Module file not found: {file_path}")

    added_dir: str | None = None
    if search_dir is not None:
        s_str = str(search_dir.resolve())
        if s_str not in sys.path:
            sys.path.insert(0, s_str)
            added_dir = s_str

    try:
        spec = importlib.util.spec_from_file_location(module_alias, str(file_path))
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not create module spec for {file_path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[module_alias] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        if added_dir is not None and added_dir in sys.path:
            sys.path.remove(added_dir)


def write_json_output(output_path: Path, payload: dict[str, Any]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
