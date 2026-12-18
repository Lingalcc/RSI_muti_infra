"""Declarative job matrix. Planning does not contact hosts or launch agents."""

from __future__ import annotations

import fnmatch
import hashlib
import re
import tomllib
from pathlib import Path

from ibench.agents import (
    ExternalCLIAgent,
    NoOpBaselineAgent,
    OpenAICompatRSIAgent,
    OracleAgent,
)
from ibench.agents.commands import CLI_COMMANDS, cli_command
from ibench.core.task_loader import discover_tasks
from ibench.runtime.factory import create_target_runtime, load_targets_config


def build_agent(spec, task):
    kind = spec["type"]
    if kind == "oracle":
        agent = OracleAgent(task.solution_dir)
    elif kind == "noop":
        agent = NoOpBaselineAgent()
    elif kind == "llm-rsi":
        if not spec.get("model") or spec.get("max_turns", 5) < 1:
            raise ValueError("llm-rsi needs a model and a positive max_turns")
        agent = OpenAICompatRSIAgent(spec["model"], spec.get("max_turns", 5), spec.get("api_base"))
    elif kind in CLI_COMMANDS:
        model = spec.get("model", "")
        fmt, command = cli_command(kind, model)
        agent = ExternalCLIAgent(command, spec["name"], fmt, model)
    elif kind == "external":
        fmt = spec.get("format", "text")
        if fmt not in {"text", "codex", "claude", "opencode"} or not spec.get("command"):
            raise ValueError("external needs a command and format text, codex, claude or opencode")
        agent = ExternalCLIAgent(spec["command"], spec["name"], fmt, spec.get("model", ""))
    else:
        raise ValueError(f"Unknown agent type {kind}")
    agent.name = spec["name"]
    agent.model_key = spec.get("model_key", "")
    agent.version = spec.get("version", "unknown")
    return agent


def agent_info(spec):
    fields = ("name", "type", "format", "model_key", "model", "version", "max_turns")
    info = {k: spec[k] for k in fields if k in spec}
    if "command" in spec:
        info["command_sha256"] = hashlib.sha256(spec["command"].encode()).hexdigest()
    return info


def _expand_agents(specs, models):
    """Only expand explicitly routed pairs. Never silently use a CLI default."""
    for spec in specs:
        if "models" not in spec:
            yield spec
            continue
        kind = spec["type"]
        keys = spec["models"]
        if kind not in CLI_COMMANDS or "model" in spec or "command" in spec:
            raise ValueError("models requires a built-in CLI type and no model or command override")
        if (
            not isinstance(keys, list)
            or not keys
            or any(not isinstance(k, str) or not re.fullmatch(r"[a-zA-Z0-9_.-]+", k) for k in keys)
            or len(set(keys)) != len(keys)
        ):
            raise ValueError("models must contain unique model aliases")
        for key in keys:
            routes = models.get(key)
            if not isinstance(routes, dict) or kind not in routes:
                raise ValueError(f"Missing route [models.{key}] for {kind}")
            yield dict(spec, model_key=key, model=routes[kind])


def _select(values, requested, label):
    if requested is None:
        return values
    wanted = {v.strip() for v in requested.split(",")}
    missing = wanted.difference(values)
    if missing:
        raise ValueError(f"Unknown {label} in job: {sorted(missing)}")
    return [v for v in values if v in wanted]


def plan_job(path: Path, targets_path=None, *, target=None, task=None, agent=None, model=None):
    path = path.resolve()
    cfg = tomllib.loads(path.read_text())
    job = cfg["job"]
    attempts = job.get("n_attempts", 1)
    if type(attempts) is not int or attempts < 1:
        raise ValueError("n_attempts must be a positive integer")
    target_file = Path(targets_path) if targets_path else path.parent / job["targets_config"]
    targets = load_targets_config(target_file)
    selected = job["targets"]
    if not isinstance(selected, list):
        raise ValueError("targets must be a list")
    specs = cfg["agents"]
    if any("model_key" in s for s in specs):
        raise ValueError("Use models to select model aliases")
    for group in (selected, [a["name"] for a in specs]):
        if not group or len(set(group)) != len(group) or any(not re.fullmatch(r"[\w.-]+", k) for k in group):
            raise ValueError("Agent and target names must be nonempty, unique and path safe")
    if not isinstance(job["tasks"], list) or not job["tasks"]:
        raise ValueError("Select at least one task")
    tasks = discover_tasks(path.parent / job["benchmarks_dir"], job["tasks"])
    if not tasks or len(set(t.task_id for t in tasks)) != len(tasks):
        raise ValueError("No matching tasks or duplicate task IDs")
    for pattern in job["tasks"]:
        if not any(
            fnmatch.fnmatch(t.task_id, pattern) or fnmatch.fnmatch(t.category, pattern) for t in tasks
        ):
            raise ValueError(f"No task matches {pattern}")
    selected = _select(selected, target, "target")
    task_ids = _select([t.task_id for t in tasks], task, "task")
    tasks = [t for t in tasks if t.task_id in task_ids]
    names = _select([s["name"] for s in specs], agent, "agent")
    specs = [s for s in _expand_agents(specs, cfg.get("models", {})) if s["name"] in names]

    def model_key(s):
        return s.get("model_key", s.get("model", ""))

    keys = _select([model_key(s) for s in specs], model, "model")
    specs = [s for s in specs if model_key(s) in keys]
    runtimes = []
    for name in selected:
        node = targets[name]
        if node.platform == "nvidia" and not node.expected_gpu:
            raise ValueError(f"Specify expected_gpu for NVIDIA target {name}")
        for manifest in tasks:
            if node.platform not in manifest.supported_platforms:
                raise ValueError(f"{manifest.task_id} cannot run on {name}")
        runtimes.append(create_target_runtime(node))
    factories, agents = [], []
    labels = set()
    for spec in specs:
        adapter = build_agent(spec, tasks[0])
        label = adapter.trial_label
        if label in labels:
            raise ValueError(f"Agent and model names produce duplicate trial label: {label}")
        labels.add(label)
        factories.append(lambda task, spec=spec: build_agent(spec, task))
        agents.append(agent_info(spec))
    plan = dict(
        targets=selected,
        tasks=[t.task_id for t in tasks],
        agents=agents,
        n_attempts=attempts,
        total_trials=len(tasks) * len(specs) * len(selected) * attempts,
        targets_sha256=hashlib.sha256(target_file.read_bytes()).hexdigest(),
        config_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    return dict(
        tasks=tasks,
        runtimes=runtimes,
        agent_factory=factories[0],
        other_factories=factories[1:],
        attempts=attempts,
        job_config=plan,
    )
