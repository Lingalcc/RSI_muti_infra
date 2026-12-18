"""Built-in zero-dependency OpenAI-compatible multi-turn RSI optimization agent."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from ibench.agents.base import AgentTrialContext, BaseAgent
from ibench.core.anti_hack import matches_any_glob
from ibench.core.trajectory import usage_metrics

FILE_BLOCK_RE = re.compile(
    r"```file:(?P<path>[^\n`]+)\n(?P<code>.*?)```",
    re.DOTALL,
)


class OpenAICompatRSIAgent(BaseAgent):
    """Multi-turn Recursive Self-Improvement (RSI) loop over any OpenAI-compatible Chat API.

    Each turn:
    1. Prompts the model with task instructions, hardware specs, current best code, and latest `dev-eval` feedback.
    2. Parses ```` ```file:relative/path.py ... ``` ```` code blocks and updates editable files.
    3. Runs `ibench-dev-eval --mode bench` on the target hardware.
    4. Tracks the highest-speedup passing snapshot so regressions never overwrite the best discovered kernel!
    """

    def __init__(
        self,
        model: str,
        max_turns: int = 5,
        api_base: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.2,
    ) -> None:
        self.model = model
        self.name = f"llm-rsi:{model}"
        self.max_turns = max_turns
        self.api_base = (api_base or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip(
            "/"
        )
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.temperature = temperature

    def _call_chat_api(self, messages: list[dict[str, str]], timeout_sec: float = 180.0) -> dict:
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY environment variable is required for llm-rsi agent")
        url = f"{self.api_base}/chat/completions"
        body = json.dumps(
            {
                "model": self.model,
                "messages": messages,
                "temperature": self.temperature,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data

    def _read_workspace_files(self, ws: Path, editable_globs: list[str]) -> str:
        chunks: list[str] = []
        for p in sorted(ws.rglob("*")):
            if not p.is_file() or "__pycache__" in p.parts:
                continue
            rel = p.relative_to(ws).as_posix()
            if rel in {"INSTRUCTION.md", "HARDWARE_CONTEXT.json"} or rel.startswith(".ibench"):
                continue
            tag = "EDITABLE" if matches_any_glob(rel, editable_globs) else "READ-ONLY"
            chunks.append(f"### {rel} [{tag}]\n```python\n{p.read_text(encoding='utf-8')}\n```")
        return "\n\n".join(chunks)

    def run(self, ctx: AgentTrialContext) -> None:
        deadline = time.monotonic() + ctx.timeout_sec

        def remaining():
            seconds = deadline - time.monotonic()
            if seconds <= 0:
                raise TimeoutError("Agent time budget exhausted")
            return seconds

        sys_prompt = (
            "You are an expert AI Infrastructure & High-Performance Kernel/Engine Optimization Agent.\n"
            "Optimize the editable files for the target hardware while preserving strict numerical correctness.\n"
            "Include a brief public optimization summary (hypothesis, change, observed result).\n"
            "Always output complete replacement files using fenced blocks formatted EXACTLY as:\n"
            "```file:relative/path.py\n<full file content>\n```\n"
            f"Editable file patterns: {ctx.editable_globs}"
        )
        user_init = (
            f"## Task Instruction\n{ctx.instruction}\n\n"
            f"## Target Hardware Context\n```json\n{json.dumps(ctx.hardware_context, indent=2)}\n```\n\n"
            f"## Starter Workspace Files\n{self._read_workspace_files(ctx.agent_workspace, ctx.editable_globs)}\n\n"
            "Propose your first optimized implementation."
        )
        messages: list[dict[str, str]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_init},
        ]
        ctx.recorder.record_step("system", "prompt", sys_prompt)
        ctx.recorder.record_step("user", "prompt", user_init)

        proposals = 0
        best_speedup = -1.0
        with tempfile.TemporaryDirectory(prefix="ibench_best_snap_") as snap_tmp:
            best_snap_dir = Path(snap_tmp) / "best"
            turns = min(self.max_turns, max(1, ctx.max_dev_evals))

            for turn in range(1, turns + 1):
                data = self._call_chat_api(messages, min(180, remaining()))
                message = data["choices"][0]["message"]
                reply = message.get("content") or ""
                summary = message.get("reasoning_summary") or ""
                if not isinstance(summary, str):
                    summary = json.dumps(summary, ensure_ascii=False)
                messages.append({"role": "assistant", "content": reply})
                ctx.recorder.record_step(
                    "agent",
                    "edit",
                    reply,
                    {"turn": turn},
                    summary=summary,
                    metrics=usage_metrics(data.get("usage") or {}),
                )

                matches = list(FILE_BLOCK_RE.finditer(reply))
                written_files: list[str] = []
                for m in matches:
                    rel_path = m.group("path").strip()
                    if matches_any_glob(rel_path, ctx.editable_globs):
                        dest = (ctx.agent_workspace / rel_path).resolve()
                        dest.relative_to(ctx.agent_workspace.resolve())
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        dest.write_text(m.group("code"), encoding="utf-8")
                        written_files.append(rel_path)

                proposals += bool(written_files)
                eval_mode = "profile" if turn < turns else "bench"
                proc = subprocess.run(
                    [str(ctx.dev_eval_bin), "--mode", eval_mode],
                    cwd=str(ctx.agent_workspace),
                    capture_output=True,
                    text=True,
                    timeout=remaining(),
                )
                fb_text = proc.stdout.strip() or proc.stderr.strip()
                ctx.recorder.record_step(
                    "tool", "dev_eval", fb_text, {"turn": turn, "written": written_files, "mode": eval_mode}
                )

                try:
                    fb: dict[str, Any] = json.loads(proc.stdout)
                except Exception:
                    fb = {"status": "ERROR", "raw": fb_text}

                if fb.get("status") in {"ERROR", "BUDGET_EXCEEDED"}:
                    raise RuntimeError("Dev-eval failed, see trajectory")
                if written_files and fb.get("status") == "PASS":
                    sp = float(fb.get("metrics", {}).get("speedup", 0.0))
                    if sp > best_speedup:
                        best_speedup = sp
                        if best_snap_dir.exists():
                            shutil.rmtree(best_snap_dir)
                        shutil.copytree(ctx.agent_workspace, best_snap_dir)

                if turn < turns:
                    next_msg = (
                        f"## Iteration {turn} Hardware Evaluation Feedback\n```json\n{fb_text}\n```\n\n"
                        "Analyze any errors or bottlenecks and output an improved version using ```file:...``` blocks."
                    )
                    messages.append({"role": "user", "content": next_msg})

            if not proposals:
                raise RuntimeError("Model returned no editable files")
            # Restore best valid RSI snapshot before exiting to Verifier!
            if best_snap_dir.is_dir():
                for item in ctx.agent_workspace.rglob("*"):
                    if (
                        item.is_file()
                        and not (best_snap_dir / item.relative_to(ctx.agent_workspace)).exists()
                    ):
                        item.unlink()
                for item in best_snap_dir.rglob("*"):
                    if item.is_file():
                        rel = item.relative_to(best_snap_dir)
                        dst = ctx.agent_workspace / rel
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(item, dst)
                ctx.recorder.record_step(
                    "agent",
                    "finish",
                    f"Restored best passing RSI snapshot (best dev speedup={best_speedup:.4f}x).",
                )
