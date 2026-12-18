"""Built-in reference agents: `OracleAgent` (for `ibench tasks check`) and `NoOpBaselineAgent`."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from ibench.agents.base import AgentTrialContext, BaseAgent


class NoOpBaselineAgent(BaseAgent):
    """Leaves the starter workspace untouched to verify baseline calibration (~1.0x speedup)."""

    name = "noop"

    def run(self, ctx: AgentTrialContext) -> None:
        ctx.recorder.record_step("agent", "prompt", "NoOp agent keeping starter workspace unmodified.")
        proc = subprocess.run(
            [str(ctx.dev_eval_bin), "--mode", "test"],
            cwd=str(ctx.agent_workspace),
            capture_output=True,
            text=True,
        )
        ctx.recorder.record_step(
            "tool",
            "dev_eval",
            proc.stdout.strip() or proc.stderr.strip(),
            {"exit_code": proc.returncode},
        )
        ctx.recorder.record_step("agent", "finish", "Starter baseline check completed.")


class OracleAgent(BaseAgent):
    """Applies the task's `solution/` directory (Harbor oracle check pattern)."""

    name = "oracle"

    def __init__(self, solution_dir: Path) -> None:
        self.solution_dir = solution_dir

    def run(self, ctx: AgentTrialContext) -> None:
        if not self.solution_dir.is_dir():
            raise FileNotFoundError(f"Task '{ctx.task_id}' has no solution/ directory for Oracle check")

        copied: list[str] = []
        for item in sorted(self.solution_dir.rglob("*")):
            if item.is_file() and "__pycache__" not in item.parts:
                rel = item.relative_to(self.solution_dir)
                dst = ctx.agent_workspace / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, dst)
                copied.append(rel.as_posix())

        ctx.recorder.record_step(
            "agent",
            "edit",
            f"Applied oracle solution files: {copied}",
            {"files": copied},
        )
        proc = subprocess.run(
            [str(ctx.dev_eval_bin), "--mode", "bench"],
            cwd=str(ctx.agent_workspace),
            capture_output=True,
            text=True,
        )
        ctx.recorder.record_step(
            "tool",
            "dev_eval",
            proc.stdout.strip() or proc.stderr.strip(),
            {"exit_code": proc.returncode},
        )
        if proc.returncode:
            raise RuntimeError("Oracle failed public benchmark, see trajectory")
        ctx.recorder.record_step("agent", "finish", "Oracle solution applied and bench-checked.")
