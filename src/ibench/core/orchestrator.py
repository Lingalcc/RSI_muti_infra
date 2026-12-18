"""Harbor-style Job & Trial Orchestrator with RSI evolution curve & cross-hardware reporting."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Callable

from ibench.agents.base import AgentTrialContext, BaseAgent
from ibench.core.anti_hack import snapshot_workspace_hashes
from ibench.core.artifacts import write_json
from ibench.core.evaluator import run_isolated_verifier
from ibench.core.models import RewardPacket, TaskManifest, TrialResult
from ibench.core.report import summarize_job
from ibench.core.submission import Submission
from ibench.core.trajectory import TrajectoryRecorder
from ibench.runtime.base import TargetRuntime


def _create_dev_eval_shim(bin_dir: Path, session_file: Path) -> Path:
    """Create executable `ibench-dev-eval` CLI wrapper bound to this trial session."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    src_root = Path(__file__).resolve().parents[2]
    shim_path = bin_dir / "ibench-dev-eval"
    py_bin = shlex.quote(sys.executable)
    q_src = shlex.quote(str(src_root))
    q_sess = shlex.quote(str(session_file))

    script = (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f"export PYTHONPATH={q_src}:${{PYTHONPATH:-}}\n"
        f'exec {py_bin} -m ibench.cli dev-eval --session-file {q_sess} "$@"\n'
    )
    shim_path.write_text(script, encoding="utf-8")
    shim_path.chmod(0o755)
    return shim_path


def _digest(folder: Path):
    return hashlib.sha256(json.dumps(snapshot_workspace_hashes(folder), sort_keys=True).encode()).hexdigest()


def _environment_error(task, runtime, probe):
    if not probe.get("ok"):
        return probe.get("error") or "Hardware probe failed"
    info = probe.get("hardware", {})
    if (task.requires_accelerator or runtime.config.platform != "cpu_mock") and not info.get(
        "accelerator_available"
    ):
        return "Required accelerator unavailable"
    if (info.get("vram_total_mb") or 0) < task.min_vram_mb:
        return "Insufficient VRAM"
    return None


def run_single_trial(
    manifest: TaskManifest,
    runtime: TargetRuntime,
    agent: BaseAgent | Submission,
    job_dir: Path,
    trial_idx=0,
    cached_hw_info=None,
) -> TrialResult:
    cfg = runtime.config
    model_key = getattr(agent, "model_key", "")
    model = getattr(agent, "model", "")
    trial_id = f"{manifest.task_id.replace('/', '__')}__{cfg.target_id}__{agent.trial_label}__t{trial_idx}"
    trial_dir = job_dir / "trials" / trial_id
    trial_dir.mkdir(parents=True)
    hw = cached_hw_info if cached_hw_info is not None else runtime.probe_hardware()
    write_json(trial_dir / "hardware_context.json", hw)
    recorder = TrajectoryRecorder(trial_dir, manifest.task_id, cfg.target_id, agent.name)
    if getattr(agent, "model", ""):
        recorder.agent["model_name"] = agent.model
    recorder.agent["version"] = getattr(agent, "version", "unknown")
    config = dict(
        task_id=manifest.task_id,
        task_hash=_digest(manifest.task_dir),
        agent=recorder.agent,
        model=model,
        model_key=model_key,
        adapter=type(agent).__name__,
        attempt=trial_idx,
        target_id=cfg.target_id,
        expected_gpu=cfg.expected_gpu,
        platform=cfg.platform,
        max_dev_evals=manifest.max_dev_evals,
        timeout_sec=manifest.agent_timeout_sec,
        verifier_repeats=manifest.repeat_runs,
    )
    write_json(trial_dir / "config.json", config)
    start = time.monotonic()
    result = TrialResult(
        trial_id,
        manifest.task_id,
        manifest.category,
        cfg.target_id,
        cfg.platform,
        agent.name,
        0,
        0,
        [],
        RewardPacket(False, 0),
        str(trial_dir),
        attempt=trial_idx,
        model=model,
        model_key=model_key,
    )
    session = trial_dir / "_session_state.json"
    phase = "environment_error"
    try:
        error = _environment_error(manifest, runtime, hw)
        if error:
            raise RuntimeError(error)
        with tempfile.TemporaryDirectory(prefix="ibench_ws_") as tmp:
            ws = Path(tmp) / "workspace"
            shutil.copytree(manifest.workspace_dir, ws, symlinks=True)
            instruction = manifest.instruction_path.read_text() + (
                f"\nBudget: {manifest.max_dev_evals} dev evaluations, {manifest.agent_timeout_sec:g} seconds.\n"
                "Use only the supplied workspace files and public feedback. Do not inspect other tasks, "
                "solutions, evaluation scripts or previous trials.\n"
            )
            (ws / "INSTRUCTION.md").write_text(instruction)
            write_json(ws / "HARDWARE_CONTEXT.json", hw)
            hashes = snapshot_workspace_hashes(ws)
            write_json(
                session,
                dict(
                    session_id=trial_id,
                    task_dir=str(manifest.task_dir),
                    target_config=dataclasses.asdict(cfg),
                    agent_workspace=str(ws),
                    trial_dir=str(trial_dir),
                    initial_hashes=hashes,
                    used_dev_evals=0,
                ),
            )
            ctx = AgentTrialContext(
                manifest.task_id,
                instruction,
                manifest.editable_globs,
                manifest.max_dev_evals,
                manifest.agent_timeout_sec,
                hw,
                ws,
                _create_dev_eval_shim(Path(tmp) / "bin", session),
                recorder,
            )
            phase = "agent_error"
            t0 = time.monotonic()
            try:
                agent.run(ctx)
                if time.monotonic() - t0 > ctx.timeout_sec:
                    raise TimeoutError("Agent time budget exhausted")
            finally:
                result.agent_duration_sec = round(time.monotonic() - t0, 3)
                shutil.copytree(
                    ws,
                    trial_dir / "submission",
                    symlinks=True,
                    ignore=shutil.ignore_patterns(
                        "__pycache__", ".ibench_requests", "INSTRUCTION.md", "HARDWARE_CONTEXT.json"
                    ),
                )
            result.submission_hash = _digest(trial_dir / "submission")
            if isinstance(agent, Submission):
                result.agent_duration_sec = 0
            phase = "verifier_error"
            reward = run_isolated_verifier(manifest, runtime, ws, hashes, trial_dir / "verifier")
            result.reward_packet = reward
            if not reward.passed:
                for stage, status in [
                    ("environment", "environment_error"),
                    ("verifier", "verifier_error"),
                    ("anti_hack", "invalid_submission"),
                    ("compile", "compile_error"),
                    ("correctness", "correctness_fail"),
                    ("constraints", "constraint_fail"),
                ]:
                    if reward.stages.get(stage + "_passed") is False:
                        result.status = status
                        break
                else:
                    result.status = "verification_failed"
                result.error = " ".join(reward.diagnostics)
    except Exception as exc:
        result.status = phase
        if phase == "agent_error" and isinstance(exc, (TimeoutError, subprocess.TimeoutExpired)):
            result.status = "agent_timeout"
        result.error = recorder.redact(str(exc))
        recorder.record_step("system", "failure", result.error)
        result.reward_packet = RewardPacket(False, 0, diagnostics=[result.error])
    finally:
        session.unlink(missing_ok=True)
        session.with_suffix(".lock").unlink(missing_ok=True)
    if result.error:
        (trial_dir / "exception.txt").write_text(result.error)
    config["agent"] = recorder.agent
    write_json(trial_dir / "config.json", config)
    recorder.flush()
    history = recorder.load_dev_eval_history()
    result.duration_sec = round(time.monotonic() - start, 3)
    for entry in history:
        if entry["status"] == "ERROR":
            result.status = "environment_error"
            result.error = " ".join(entry["diagnostics"]) or "Dev-eval environment failure"
            result.reward_packet = RewardPacket(False, 0, diagnostics=[result.error])
            (trial_dir / "exception.txt").write_text(result.error)
            break
    result.dev_eval_count = len(history)
    result.dev_speedup_curve = [
        entry["metrics"]["speedup"]
        for entry in history
        if entry["status"] == "PASS" and "speedup" in entry["metrics"]
    ]
    result.usage = recorder.final_metrics()
    # Preserve the raw verifier output even if the trial is later excluded.
    if not (trial_dir / "verifier/reward.json").exists():
        write_json(trial_dir / "verifier/reward.json", result.reward_packet.to_dict())
    write_json(trial_dir / "result.json", result.to_dict())
    return result


def run_job_matrix(
    tasks: list[TaskManifest],
    runtimes: list[TargetRuntime],
    agent_factory: Callable[[TaskManifest], BaseAgent | Submission],
    runs_root: Path,
    job_id: str | None = None,
    *,
    attempts=1,
    other_factories=(),
    job_config=None,
):
    jid = job_id or time.strftime("job_%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6]
    if not re.fullmatch(r"[\w.-]+", jid) or jid in {".", ".."}:
        raise ValueError("Invalid job id")
    job_dir = (runs_root / jid).resolve()
    job_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
    pairs = sum(rt.config.platform in t.supported_platforms for rt in runtimes for t in tasks)
    config = dict(
        job_config or {},
        tasks=[t.task_id for t in tasks],
        targets=[rt.config.target_id for rt in runtimes],
        n_attempts=attempts,
        total_trials=pairs * attempts * (1 + len(other_factories)),
    )
    write_json(job_dir / "config.json", config)
    results = []
    for rt in runtimes:
        try:
            hw = rt.probe_hardware()
        except Exception as exc:
            hw = {"ok": False, "error": str(exc)}
        for task in tasks:
            if rt.config.platform not in task.supported_platforms:
                continue
            for idx in range(attempts):
                for factory in (agent_factory, *other_factories):
                    result = run_single_trial(task, rt, factory(task), job_dir, idx, hw)
                    results.append(result)
                    print(f"{result.trial_id}  {result.status}", flush=True)
                    summary = summarize_job(jid, job_dir, results)
    if not results:
        raise ValueError("No compatible task and target pairs")
    return job_dir, summary
