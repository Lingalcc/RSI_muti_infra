"""BaseAgent interface for decoupled Agent integration (Harbor-compatible)."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ibench.core.trajectory import TrajectoryRecorder


@dataclass
class AgentTrialContext:
    task_id: str
    instruction: str
    editable_globs: list[str]
    max_dev_evals: int
    timeout_sec: float
    hardware_context: dict[str, Any]
    agent_workspace: Path
    dev_eval_bin: Path  # Executable `ibench-dev-eval` shim bound to this trial session
    recorder: TrajectoryRecorder


class BaseAgent(ABC):
    """Unified interface for External CLI Coding Agents, Built-in LLM RSI Agents, and Oracle Agents."""

    name: str = "base"

    model_key: str = ""

    @property
    def trial_label(self):
        name = re.sub(r"[^a-zA-Z0-9_.-]", "_", self.name)
        return f"{name}__{self.model_key}" if self.model_key else name

    @abstractmethod
    def run(self, ctx: AgentTrialContext) -> None:
        """Explore and edit files inside `ctx.agent_workspace`, calling `ctx.dev_eval_bin` as needed."""
