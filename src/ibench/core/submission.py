"""Replay an entire saved workspace, including deletions, without invoking an agent."""

import shutil
from dataclasses import dataclass
from pathlib import Path

from ibench.agents.base import AgentTrialContext


@dataclass(frozen=True)
class Submission:
    source: Path
    name = trial_label = "submission"

    def run(self, ctx: AgentTrialContext) -> None:
        # The verifier audits the replacement against the same starter hashes as a live trial.
        ws = ctx.agent_workspace
        for item in ws.iterdir():
            if item.name in {"INSTRUCTION.md", "HARDWARE_CONTEXT.json"}:
                continue
            if item.is_symlink() or item.is_file():
                item.unlink()
            else:
                shutil.rmtree(item)
        shutil.copytree(self.source, ws, dirs_exist_ok=True, symlinks=True)
