"""Harbor-Infra Task Spec v1 loader and directory structure validator."""

from __future__ import annotations

import fnmatch
import tomllib
from pathlib import Path

from ibench.core.models import TaskManifest


class TaskSpecError(ValueError):
    """Raised when a task directory violates the Harbor-Infra Task Spec."""


def load_task_manifest(task_dir: Path) -> TaskManifest:
    """Load and validate a single task directory containing `task.toml`."""
    task_dir = task_dir.resolve()
    toml_path = task_dir / "task.toml"
    if not toml_path.is_file():
        raise TaskSpecError(f"Missing task.toml in {task_dir}")

    with toml_path.open("rb") as f:
        raw = tomllib.load(f)

    schema_version = str(raw.get("schema_version", "1.0"))
    task_sec = raw.get("task", {})
    ws_sec = raw.get("workspace", {})
    budget_sec = raw.get("agent_budget", {})
    ver_sec = raw.get("verifier", {})
    env_sec = raw.get("environment", {})

    task_id = str(task_sec.get("id", "")).strip()
    if not task_id or any(part in {"", ".", ".."} for part in task_id.split("/")):
        raise TaskSpecError(f"{toml_path}: [task].id is required")

    manifest = TaskManifest(
        schema_version=schema_version,
        task_id=task_id,
        title=str(task_sec.get("title", task_id)),
        category=str(task_sec.get("category", "kernel")),
        difficulty=str(task_sec.get("difficulty", "medium")),
        supported_platforms=[
            str(p) for p in task_sec.get("supported_platforms", ["nvidia", "metax", "ascend", "cpu_mock"])
        ],
        editable_globs=[str(g) for g in ws_sec.get("editable_globs", ["**/*"])],
        forbidden_calls=[str(c) for c in ws_sec.get("forbidden_calls", [])],
        agent_timeout_sec=float(budget_sec.get("timeout_sec", 600.0)),
        max_dev_evals=int(budget_sec.get("max_dev_evals", 15)),
        verifier_timeout_sec=float(ver_sec.get("timeout_sec", 180.0)),
        repeat_runs=max(1, int(ver_sec.get("repeat_runs", 3))),
        requires_accelerator=bool(env_sec.get("requires_accelerator", False)),
        min_vram_mb=int(env_sec.get("min_vram_mb", 0)),
        shared_readonly_mounts=[str(m) for m in env_sec.get("shared_readonly_mounts", [])],
        task_dir=task_dir,
    )

    validate_task_layout(manifest)
    return manifest


def validate_task_layout(manifest: TaskManifest) -> None:
    """Verify required files and directories exist for a Harbor-Infra task."""
    if not manifest.instruction_path.is_file():
        raise TaskSpecError(f"Task '{manifest.task_id}': missing instruction.md")
    if not manifest.workspace_dir.is_dir():
        raise TaskSpecError(f"Task '{manifest.task_id}': missing workspace/ directory")
    if not manifest.dev_eval_script.is_file():
        raise TaskSpecError(f"Task '{manifest.task_id}': missing eval/dev_eval.py")
    if not manifest.verify_script.is_file():
        raise TaskSpecError(f"Task '{manifest.task_id}': missing eval/verify.py")


def discover_tasks(benchmarks_root: Path, patterns: list[str] | None = None) -> list[TaskManifest]:
    """Discover all tasks under `benchmarks_root`, optionally filtered by glob patterns."""
    benchmarks_root = benchmarks_root.resolve()
    if not benchmarks_root.is_dir():
        return []

    manifests: list[TaskManifest] = []
    for toml_path in sorted(benchmarks_root.rglob("task.toml")):
        manifest = load_task_manifest(toml_path.parent)
        if patterns:
            if not any(
                fnmatch.fnmatch(manifest.task_id, pat) or fnmatch.fnmatch(manifest.category, pat)
                for pat in patterns
            ):
                continue
        manifests.append(manifest)
    return manifests
