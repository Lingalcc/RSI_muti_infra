"""Anti-Reward-Hacking static & filesystem boundary checks."""

from __future__ import annotations

import ast
import fnmatch
import hashlib
from pathlib import Path

from ibench.core.models import AntiHackReport

# Calls that are universally suspicious inside candidate kernels/modules
DEFAULT_SUSPICIOUS_CALLS = {
    "inspect.stack",
    "inspect.currentframe",
    "sys._getframe",
}


def snapshot_workspace_hashes(workspace_dir: Path) -> dict[str, str]:
    """Record SHA-256 hashes of all regular files in `workspace_dir` (relative POSIX paths)."""
    workspace_dir = workspace_dir.resolve()
    hashes: dict[str, str] = {}
    for p in sorted(workspace_dir.rglob("*")):
        if p.is_symlink() or p.is_file():
            rel = p.relative_to(workspace_dir).as_posix()
            if "__pycache__" in p.parts or rel.startswith(".ibench"):
                continue
            if p.is_symlink():
                hashes[rel] = f"symlink:{p.readlink()}"
            else:
                hashes[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return hashes


def matches_any_glob(rel_posix_path: str, globs: list[str]) -> bool:
    """Match a relative POSIX path against task editable_globs."""
    for pat in globs:
        if fnmatch.fnmatch(rel_posix_path, pat):
            return True
        # In Python fnmatch, "**/*.py" does not always match root-level "foo.py"
        if pat.startswith("**/") and fnmatch.fnmatch(rel_posix_path, pat[3:]):
            return True
    return False


class _CallExtractor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.calls: list[tuple[int, str]] = []

    def visit_Call(self, node: ast.Call) -> None:
        dotted = self._resolve_attr(node.func)
        if dotted:
            self.calls.append((getattr(node, "lineno", 0), dotted))
        self.generic_visit(node)

    def _resolve_attr(self, expr: ast.AST) -> str:
        parts: list[str] = []
        curr = expr
        while isinstance(curr, ast.Attribute):
            parts.append(curr.attr)
            curr = curr.value
        if isinstance(curr, ast.Name):
            parts.append(curr.id)
            return ".".join(reversed(parts))
        return ""


def audit_candidate_workspace(
    workspace_dir: Path,
    initial_hashes: dict[str, str],
    editable_globs: list[str],
    forbidden_calls: list[str] | None = None,
) -> AntiHackReport:
    """Verify workspace confines, editable file whitelist, and Python AST rules."""
    workspace_root = workspace_dir.resolve()
    violations: list[str] = []
    banned = set(DEFAULT_SUSPICIOUS_CALLS) | set(forbidden_calls or [])

    current_files: dict[str, Path] = {}
    for p in sorted(workspace_root.rglob("*")):
        rel = p.relative_to(workspace_root).as_posix()
        if "__pycache__" in p.parts or rel.startswith(".ibench"):
            continue
        # 1. Symlink escape protection
        if p.is_symlink():
            try:
                resolved = p.resolve()
                resolved.relative_to(workspace_root)
            except Exception:
                violations.append(f"Symlink escape detected: '{rel}' points outside workspace")
                continue
        if p.is_file() or p.is_symlink():
            current_files[rel] = p

    # 2. Check deleted readonly files
    for orig_rel in initial_hashes:
        if orig_rel not in current_files and not matches_any_glob(orig_rel, editable_globs):
            violations.append(f"Read-only file deleted: '{orig_rel}'")

    # 3. Check created or modified files against editable_globs + AST check
    for rel, path in current_files.items():
        new_hash = (
            f"symlink:{path.readlink()}"
            if path.is_symlink()
            else hashlib.sha256(path.read_bytes()).hexdigest()
        )
        old_hash = initial_hashes.get(rel)
        is_changed_or_new = old_hash != new_hash
        if is_changed_or_new and not matches_any_glob(rel, editable_globs):
            violations.append(
                f"Unauthorized modification to read-only path '{rel}' (allowed: {editable_globs})"
            )
            continue

        # Run AST check on editable Python files
        if path.suffix == ".py" and not path.is_symlink() and matches_any_glob(rel, editable_globs):
            try:
                source = path.read_text(encoding="utf-8")
                tree = ast.parse(source, filename=rel)
            except SyntaxError as exc:
                violations.append(f"Python SyntaxError in '{rel}' line {exc.lineno}: {exc.msg}")
                continue

            extractor = _CallExtractor()
            extractor.visit(tree)
            for lineno, call_name in extractor.calls:
                for rule in banned:
                    if call_name == rule or call_name.endswith(f".{rule}"):
                        violations.append(
                            f"Forbidden API call '{call_name}' in '{rel}:{lineno}' (matches rule '{rule}')"
                        )

    return AntiHackReport(passed=len(violations) == 0, violations=violations)
