"""External CLI adapter. A controller-side relay keeps SSH outside the CLI sandbox."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
from datetime import datetime, timezone

from ibench.agents.base import AgentTrialContext, BaseAgent
from ibench.agents.events import CLIEvents

# Only the request mode crosses this boundary. Neither SSH config nor session state is needed by the CLI.
_RELAY = """#!/usr/bin/env python3
import argparse, json, time, uuid
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument("--mode", choices=["bench", "profile", "test"], default="bench")
mode = p.parse_args().mode
queue = Path(__file__).resolve().parent
request = queue / (uuid.uuid4().hex + "." + mode)
request.touch()
reply = request.with_suffix(".json")
while not reply.exists():
    time.sleep(.05)
data = reply.read_text()
reply.unlink()
print(data)
raise SystemExit(0 if json.loads(data)["status"] == "PASS" else 1)
"""


class ExternalCLIAgent(BaseAgent):
    def __init__(self, cmd_template: str, agent_label="external-cli", event_format="text", model=""):
        self.cmd_template = cmd_template
        self.name = agent_label
        self.event_format = event_format
        self.model = model

    def run(self, ctx: AgentTrialContext) -> None:
        ws = ctx.agent_workspace
        relay = ws / ".ibench_requests" / "ibench-dev-eval"
        relay.parent.mkdir()
        relay.write_text(_RELAY)
        relay.chmod(0o755)
        queue = ws / ".ibench_requests"

        env = dict(
            os.environ,
            PATH=f"{relay.parent}:{os.environ.get('PATH', '')}",
            IBENCH_WORKSPACE=str(ws),
            IBENCH_INSTRUCTION_FILE=str(ws / "INSTRUCTION.md"),
            IBENCH_HARDWARE_FILE=str(ws / "HARDWARE_CONTEXT.json"),
            IBENCH_MAX_DEV_EVALS=str(ctx.max_dev_evals),
            IBENCH_MODEL=self.model,
            IBENCH_DEV_EVAL=str(relay),
        )
        r = ctx.recorder
        r.extra["event_format"] = self.event_format
        r.record_step("user", "prompt", ctx.instruction, {"hardware": ctx.hardware_context})
        events = CLIEvents(r)
        deadline = time.monotonic() + ctx.timeout_sec
        log = r.agent_dir / "stdout.log"
        err = r.agent_dir / "stderr.log"
        # Parse complete JSON lines as they arrive. Keep incomplete lines for the next poll.
        with err.open("w") as stderr:
            spool = ws.parent / "cli.stdout"
            with spool.open("wb") as out, spool.open("rb") as stream, log.open("w") as clean:

                def drain(final=False):
                    while True:
                        pos = stream.tell()
                        line = stream.readline()
                        if not line:
                            return
                        if not final and not line.endswith(b"\n"):
                            stream.seek(pos)
                            return
                        text = r.redact(line.decode(errors="replace"))
                        if self.event_format == "text":
                            clean.write(text)
                            continue
                        try:
                            event = json.loads(text)
                            msg = event.get("message")
                            if isinstance(msg, dict) and isinstance(msg.get("content"), list):
                                msg["content"] = [
                                    b
                                    for b in msg["content"]
                                    if isinstance(b, dict)
                                    and b.get("type")
                                    in ("text", "tool_use", "tool_result", "reasoning_summary")
                                ]
                            clean.write(json.dumps(event, ensure_ascii=False) + "\n")
                            clean.flush()
                            events.ingest(event, datetime.now(timezone.utc).isoformat())
                        except (ValueError, KeyError, TypeError, AttributeError):
                            r.extra["unparsed_events"] = r.extra.get("unparsed_events", 0) + 1

                proc = subprocess.Popen(
                    ["bash", "-c", self.cmd_template],
                    cwd=ws,
                    env=env,
                    stdout=out,
                    stderr=stderr,
                    stdin=subprocess.DEVNULL,
                    start_new_session=True,
                )
                try:
                    while proc.poll() is None:
                        drain()
                        if time.monotonic() >= deadline:
                            raise TimeoutError("Agent timed out")
                        for req in sorted(queue.iterdir()):
                            mode = req.suffix[1:]
                            if mode not in {"test", "bench", "profile"}:
                                continue
                            req.unlink()
                            result = subprocess.run(
                                [str(ctx.dev_eval_bin), "--mode", mode],
                                cwd=ws,
                                capture_output=True,
                                text=True,
                                timeout=max(0.01, deadline - time.monotonic()),
                            )
                            data = result.stdout.strip() or json.dumps(
                                {"status": "ERROR", "error": result.stderr}
                            )
                            fb = json.loads(data)
                            r.record_step(
                                "tool", "dev_eval", data, {"iteration": fb.get("iteration"), "mode": mode}
                            )
                            tmp = req.with_suffix(".tmp")
                            tmp.write_text(data)
                            tmp.replace(req.with_suffix(".json"))
                        time.sleep(0.05)
                finally:
                    if proc.poll() is None:
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        proc.wait()
                    drain(final=True)
                    clean.flush()
                    err.write_text(r.redact(err.read_text(errors="replace")))
                    if self.event_format == "text":
                        r.record_step("agent", "output", log.read_text())
                    else:
                        r.extra["event_count"] = events.count
                r.record_step("system", "exit", f"CLI exit {proc.returncode}")
        if proc.returncode or events.failed or (self.event_format != "text" and not events.completed):
            raise RuntimeError(f"CLI failed or stream incomplete (exit {proc.returncode}), see agent logs")
