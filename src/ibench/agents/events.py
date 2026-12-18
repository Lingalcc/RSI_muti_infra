"""Translate public Codex, OpenCode and Claude Code events to ATIF."""

import json

from ibench.core.trajectory import TrajectoryRecorder, usage_metrics


class CLIEvents:
    def __init__(self, recorder: TrajectoryRecorder):
        self.recorder = recorder
        self.pending = {}
        self.failed = False
        self.completed = False
        self.count = 0

    def ingest(self, event: dict, timestamp: str):
        r = self.recorder
        kind = event.get("type")
        self.count += 1

        def emit(action, text="", role="agent", **kwargs):
            return r.record_step(role, action, text, timestamp=timestamp, **kwargs)

        if r.extra.get("event_format") == "opencode":
            part = event.get("part", {})
            if kind == "text":
                emit("message", part["text"])
            elif kind == "tool_use":
                state = part["state"]
                emit(
                    part["tool"],
                    str(state.get("output", state.get("error", ""))),
                    "tool",
                    call_id=part.get("callID"),
                    arguments=state.get("input", {}),
                )
            elif kind == "step_finish":
                tokens = part.get("tokens", {})
                metrics = usage_metrics(
                    dict(
                        input_tokens=tokens.get("input"),
                        output_tokens=tokens.get("output"),
                        cost_usd=part.get("cost"),
                    )
                )
                emit("usage", metrics=metrics)
                self.completed = part.get("reason") in {"stop", "end_turn"}
            elif kind == "error":
                self.failed = True
                emit("error", str(event.get("error")), "system")
            return

        if kind == "item.completed":
            item = event["item"]
            typ = item["type"]
            if typ == "agent_message":
                emit("message", item["text"])
            elif typ == "reasoning":
                # The public CLI event contains a short summary. Never read private session files.
                emit("summary", summary=item.get("text", ""))
            elif typ in {"command_execution", "file_change", "mcp_tool_call", "web_search"}:
                args = {
                    k: item[k]
                    for k in ("command", "changes", "arguments", "tool", "server", "query")
                    if k in item
                }
                result = item.get("aggregated_output", item.get("result", item.get("status", "")))
                emit(
                    typ,
                    result if isinstance(result, str) else json.dumps(result),
                    "tool",
                    arguments=args,
                    call_id=item.get("id"),
                    metadata={"exit_code": item.get("exit_code"), "status": item.get("status")},
                )
        elif kind == "turn.completed":
            emit("usage", metrics=usage_metrics(event.get("usage") or {}))
            self.completed = True
        elif kind == "turn.failed":
            self.failed = True
            emit("error", str(event.get("error")), "system")
        elif kind == "system" and event.get("subtype") == "init":
            if event.get("model"):
                r.agent["model_name"] = event["model"]
            if event.get("claude_code_version"):
                r.agent["version"] = event["claude_code_version"]
        elif kind in {"assistant", "user"}:
            msg = event.get("message", {})
            for block in msg.get("content", []):
                if not isinstance(block, dict):
                    continue
                typ = block.get("type")
                if typ == "text":
                    emit("message", block["text"], "agent" if kind == "assistant" else "user")
                elif typ == "tool_use":
                    step = emit(block["name"], "", "tool", call_id=block["id"], arguments=block["input"])
                    step.pop("observation")
                    self.pending[block["id"]] = step
                elif typ == "tool_result":
                    cid = block["tool_use_id"]
                    step = self.pending.pop(cid, None)
                    if step:
                        output = block.get("content", "")
                        if not isinstance(output, str):
                            output = json.dumps(output, ensure_ascii=False)
                        step["observation"] = {"results": [{"source_call_id": cid, "content": output}]}
                elif typ == "reasoning_summary":
                    emit("summary", summary=block.get("text", ""))
        elif kind == "result":
            self.failed = bool(event.get("is_error"))
            self.completed = True
            r.totals = usage_metrics({**(event.get("usage") or {}), "cost_usd": event.get("total_cost_usd")})
            emit("result", str(event.get("result", "")))
