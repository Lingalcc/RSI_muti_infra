"""Harbor ATIF v1.8. Only record explicitly emitted messages and reasoning summaries."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def usage_metrics(usage: dict) -> dict:
    metrics = {}
    for key, alt in (
        ("prompt_tokens", "input_tokens"),
        ("completion_tokens", "output_tokens"),
        ("cached_tokens", "cached_input_tokens"),
        ("cost_usd", "total_cost_usd"),
    ):
        value = usage.get(key, usage.get(alt))
        if isinstance(value, (float, int)):
            metrics[key] = value
    details = usage.get("completion_tokens_details") or {}
    reasoning = details.get("reasoning_tokens", usage.get("reasoning_output_tokens"))
    if reasoning is not None:
        metrics["extra"] = {"reasoning_tokens": reasoning}
    if "cached_tokens" in (usage.get("prompt_tokens_details") or {}):
        metrics["cached_tokens"] = usage["prompt_tokens_details"]["cached_tokens"]
    if "cache_read_input_tokens" in usage:
        metrics["cached_tokens"] = usage["cache_read_input_tokens"]
        metrics["prompt_tokens"] = (
            metrics.get("prompt_tokens", 0)
            + metrics["cached_tokens"]
            + usage.get("cache_creation_input_tokens", 0)
        )
    return metrics


class TrajectoryRecorder:
    def __init__(self, trial_dir: Path, task_id: str, target_id: str, agent_name: str):
        self.agent_dir = trial_dir / "agent"
        self.agent_dir.mkdir(parents=True, exist_ok=True)
        self.history_file = trial_dir / "dev_eval_history.jsonl"
        self.steps: list[dict] = []
        self.agent = {"name": agent_name, "version": "unknown"}
        self.extra = {"task_id": task_id, "target_id": target_id, "reasoning_summary_available": False}
        self.session = f"{trial_dir.parent.parent.name}/{trial_dir.name}"
        self.totals = {}
        self._keys = [
            v
            for k, v in os.environ.items()
            if k.endswith(("_TOKEN", "_API_KEY", "_PASSWORD")) and len(v) >= 8
        ]

    def redact(self, text: str) -> str:
        for key in self._keys:
            text = text.replace(key, "[redacted]")
        return text

    def record_step(
        self,
        role: str,
        action_type: str,
        content: str,
        metadata: dict[str, Any] | None = None,
        *,
        summary="",
        metrics=None,
        tool_name="",
        arguments=None,
        call_id="",
        timestamp=None,
    ):
        idx = len(self.steps) + 1
        step = {
            "step_id": idx,
            "timestamp": timestamp or datetime.now(timezone.utc).isoformat(),
            "source": "agent" if role == "tool" else role,
            "message": content,
            "extra": {"action_type": action_type, **(metadata or {})},
        }
        if role == "tool":
            cid = call_id or f"call-{idx}"
            step.update(
                message=tool_name or action_type,
                tool_calls=[
                    dict(
                        tool_call_id=cid,
                        function_name=tool_name or action_type,
                        arguments=arguments or metadata or {},
                    )
                ],
                observation={"results": [dict(source_call_id=cid, content=content)]},
            )
        if summary:
            step["reasoning_content"] = summary
            self.extra["reasoning_summary_available"] = True
        if metrics:
            step["metrics"] = metrics
        self.steps.append(step)
        self.flush()
        return step

    def final_metrics(self):
        totals = {"total_steps": len(self.steps)}
        for name in ("prompt_tokens", "completion_tokens", "cached_tokens", "cost_usd"):
            values = [s["metrics"][name] for s in self.steps if name in s.get("metrics", {})]
            if values:
                totals["total_" + name] = sum(values)
            if name in self.totals:
                totals["total_" + name] = self.totals[name]
        return totals

    def flush(self) -> Path:
        path = self.agent_dir / "trajectory.json"
        data = dict(
            schema_version="ATIF-v1.8",
            session_id=self.session,
            agent=self.agent,
            steps=self.steps,
            final_metrics=self.final_metrics(),
            extra=self.extra,
        )
        tmp = path.with_suffix(".tmp")
        tmp.write_text(self.redact(json.dumps(data, indent=2, ensure_ascii=False)), encoding="utf-8")
        tmp.replace(path)
        return path

    def load_dev_eval_history(self) -> list[dict[str, Any]]:
        if not self.history_file.is_file():
            return []
        return [json.loads(line) for line in self.history_file.read_text().splitlines() if line.strip()]
