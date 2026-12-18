"""Dual-stage evaluation engine: Mid-trial `dev-eval` bridge + Post-trial isolated `Verifier`."""

from __future__ import annotations

import fcntl
import hashlib
import json
import shutil
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ibench.core.anti_hack import audit_candidate_workspace, snapshot_workspace_hashes
from ibench.core.models import FeedbackPacket, RewardPacket, TargetConfig, TaskManifest
from ibench.core.task_loader import load_task_manifest
from ibench.runtime.base import TargetRuntime
from ibench.runtime.factory import create_target_runtime


def _copy_clean_workspace(src: Path, dst: Path) -> None:
    def _ignore(_dir: str, names: list[str]) -> set[str]:
        return {
            n
            for n in names
            if n
            in {"__pycache__", ".ibench_requests", ".ibench_bin", "INSTRUCTION.md", "HARDWARE_CONTEXT.json"}
        }

    shutil.copytree(src, dst, symlinks=True, ignore=_ignore)


def _worker_command(config, manifest, script):
    cmd = [config.python_bin]
    if config.platform == "nvidia":
        cmd += ["-m", "ibench.kits.device_check", str(manifest.min_vram_mb)]
    return [*cmd, script]


def _attach_device(raw, config, bundle_dir, res):
    metrics = raw.setdefault("metrics", {})
    metrics["locked_device_id"] = res.locked_device_id
    if config.platform == "nvidia":
        path = bundle_dir / "outputs/device.json"
        info = json.loads(path.read_text()) if path.is_file() else {}
        metrics.update(info)
        if info.get("actual_backend") != "cuda":
            raw.update(passed=False, reward=0, environment_error=True)
            raw.setdefault("diagnostics", []).append(info.get("error", "Missing CUDA worker record"))
    if res.timed_out or res.exit_code != 0:
        raw.update(passed=False, reward=0)


def execute_dev_eval_from_session(session_file: Path, mode: str = "bench") -> FeedbackPacket:
    # Serialize concurrent CLI requests so each evaluation spends a distinct budget slot.
    with session_file.with_suffix(".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _evaluate(session_file, mode)


def _evaluate(session_file: Path, mode: str = "bench") -> FeedbackPacket:
    """Entrypoint invoked by `ibench dev-eval` CLI shim during an Agent's RSI loop."""
    if mode not in {"test", "bench", "profile"}:
        raise ValueError(f"Invalid dev-eval mode '{mode}'. Choose from: test, bench, profile")

    state = json.loads(session_file.read_text(encoding="utf-8"))
    state["started"] = time.monotonic()
    manifest = load_task_manifest(Path(state["task_dir"]))
    target_cfg = TargetConfig(**state["target_config"])
    runtime = create_target_runtime(target_cfg)

    session_id = str(state["session_id"])
    agent_ws = Path(state["agent_workspace"])
    trial_dir = Path(state["trial_dir"])
    initial_hashes: dict[str, str] = dict(state["initial_hashes"])
    used_evals = int(state.get("used_dev_evals", 0))
    best_speedup = float(state.get("best_speedup_so_far", 0.0))

    if used_evals >= manifest.max_dev_evals:
        return FeedbackPacket(
            session_id=session_id,
            iteration=used_evals,
            task_id=manifest.task_id,
            target_id=target_cfg.target_id,
            platform=target_cfg.platform,
            mode=mode,
            status="BUDGET_EXCEEDED",
            anti_hack={"passed": True, "violations": []},
            stages={"compile_passed": False, "correctness_passed": False},
            diagnostics=[
                f"Maximum dev-eval budget ({manifest.max_dev_evals}) reached. Finish trial to submit."
            ],
            best_speedup_so_far=best_speedup,
            remaining_dev_evals=0,
        )

    iteration = used_evals + 1
    remaining = max(0, manifest.max_dev_evals - iteration)

    # 1. Static Anti-Hack & Editable File Boundary Audit
    ah_report = audit_candidate_workspace(
        workspace_dir=agent_ws,
        initial_hashes=initial_hashes,
        editable_globs=manifest.editable_globs,
        forbidden_calls=manifest.forbidden_calls,
    )
    if not ah_report.passed:
        pkt = FeedbackPacket(
            session_id=session_id,
            iteration=iteration,
            task_id=manifest.task_id,
            target_id=target_cfg.target_id,
            platform=target_cfg.platform,
            mode=mode,
            status="FAIL",
            anti_hack=ah_report.to_dict(),
            stages={"anti_hack_passed": False, "compile_passed": False, "correctness_passed": False},
            diagnostics=ah_report.violations,
            best_speedup_so_far=best_speedup,
            remaining_dev_evals=remaining,
        )
        _persist_dev_eval_state(session_file, state, trial_dir, iteration, best_speedup, pkt)
        return pkt

    # 2. Build isolated bundle WITHOUT `verify.py` or `solution/`
    with tempfile.TemporaryDirectory(prefix="ibench_deveval_") as tmp:
        bundle_dir = Path(tmp)
        candidate = trial_dir / "candidates" / f"{iteration:04d}"
        _copy_clean_workspace(agent_ws, candidate)
        hashes = snapshot_workspace_hashes(candidate)
        state["candidate_hash"] = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
        shutil.copytree(candidate, bundle_dir / "candidate", symlinks=True)
        if manifest.baseline_dir.is_dir():
            shutil.copytree(manifest.baseline_dir, bundle_dir / "baseline")
        # Copy helper files in eval/ EXCEPT verify.py so private verifier is physically absent!
        eval_dst = bundle_dir / "eval"
        eval_dst.mkdir(parents=True, exist_ok=True)
        for item in manifest.eval_dir.iterdir():
            if item.name == "verify.py" or item.name == "__pycache__":
                continue
            if item.is_dir():
                shutil.copytree(item, eval_dst / item.name)
            else:
                shutil.copy2(item, eval_dst / item.name)

        res = runtime.run_bundle(
            run_id=f"{session_id}_dev{iteration}_{uuid.uuid4().hex[:6]}",
            local_bundle_dir=bundle_dir,
            inner_cmd=[
                *_worker_command(target_cfg, manifest, "eval/dev_eval.py"),
                "--mode",
                mode,
                "--output",
                "outputs/feedback.json",
            ],
            need_device_lock=True,
            timeout_sec=manifest.verifier_timeout_sec,
            extra_shared_mounts=manifest.shared_readonly_mounts,
            fetch_rel_paths=["outputs"],
        )

        fb_path = bundle_dir / "outputs" / "feedback.json"
        if fb_path.is_file():
            raw = json.loads(fb_path.read_text(encoding="utf-8"))
        else:
            err_msg = (
                "Timed out during dev-eval" if res.timed_out else (res.stderr.strip() or res.stdout.strip())
            )
            raw = {
                "passed": False,
                "stages": {"compile_passed": False, "correctness_passed": False},
                "metrics": {},
                "diagnostics": [err_msg or f"dev_eval exited with code {res.exit_code}"],
                "profiler_hints": [],
            }

        _attach_device(raw, target_cfg, bundle_dir, res)

    passed = bool(raw.get("passed", False))
    metrics = dict(raw.get("metrics", {}))
    if passed and "speedup" in metrics:
        try:
            best_speedup = max(best_speedup, float(metrics["speedup"]))
        except (TypeError, ValueError):
            pass

    stages = {"anti_hack_passed": True, **{str(k): bool(v) for k, v in raw.get("stages", {}).items()}}
    pkt = FeedbackPacket(
        session_id=session_id,
        iteration=iteration,
        task_id=manifest.task_id,
        target_id=target_cfg.target_id,
        platform=target_cfg.platform,
        mode=mode,
        status="ERROR" if raw.get("environment_error") else ("PASS" if passed else "FAIL"),
        anti_hack=ah_report.to_dict(),
        stages=stages,
        metrics=metrics,
        diagnostics=[str(d) for d in raw.get("diagnostics", [])],
        profiler_hints=[str(h) for h in raw.get("profiler_hints", [])],
        best_speedup_so_far=round(best_speedup, 4),
        remaining_dev_evals=remaining,
    )
    _persist_dev_eval_state(session_file, state, trial_dir, iteration, best_speedup, pkt)
    return pkt


def _persist_dev_eval_state(
    session_file: Path,
    state: dict[str, Any],
    trial_dir: Path,
    iteration: int,
    best_speedup: float,
    pkt: FeedbackPacket,
) -> None:
    pkt.candidate_hash = state.pop("candidate_hash", "")
    pkt.timestamp = datetime.now(timezone.utc).isoformat()
    pkt.duration_sec = round(time.monotonic() - state.pop("started"), 4)
    state["used_dev_evals"] = iteration
    state["best_speedup_so_far"] = best_speedup
    session_file.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    hist_path = trial_dir / "dev_eval_history.jsonl"
    with hist_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(pkt.to_dict(), ensure_ascii=False) + "\n")


def run_isolated_verifier(
    manifest: TaskManifest,
    runtime: TargetRuntime,
    candidate_workspace: Path,
    initial_hashes: dict[str, str],
    verifier_dir: Path,
) -> RewardPacket:
    """Harbor-style post-trial isolated Verifier writing authoritative `verifier/reward.json`."""
    verifier_dir.mkdir(parents=True, exist_ok=True)
    ah_report = audit_candidate_workspace(
        workspace_dir=candidate_workspace,
        initial_hashes=initial_hashes,
        editable_globs=manifest.editable_globs,
        forbidden_calls=manifest.forbidden_calls,
    )
    if not ah_report.passed:
        reward_pkt = RewardPacket(
            passed=False,
            reward=0.0,
            stages={"anti_hack_passed": False, "compile_passed": False, "correctness_passed": False},
            metrics={},
            diagnostics=ah_report.violations,
        )
        (verifier_dir / "reward.json").write_text(
            json.dumps(reward_pkt.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return reward_pkt

    with tempfile.TemporaryDirectory(prefix="ibench_verify_") as tmp:
        bundle_dir = Path(tmp)
        _copy_clean_workspace(candidate_workspace, bundle_dir / "candidate")
        if manifest.baseline_dir.is_dir():
            shutil.copytree(manifest.baseline_dir, bundle_dir / "baseline")
        shutil.copytree(manifest.eval_dir, bundle_dir / "eval")

        res = runtime.run_bundle(
            run_id=f"verify_{uuid.uuid4().hex[:10]}",
            local_bundle_dir=bundle_dir,
            inner_cmd=[
                *_worker_command(runtime.config, manifest, "eval/verify.py"),
                "--repeat",
                str(manifest.repeat_runs),
                "--output",
                "outputs/reward.json",
            ],
            need_device_lock=True,
            timeout_sec=manifest.verifier_timeout_sec,
            extra_shared_mounts=manifest.shared_readonly_mounts,
            fetch_rel_paths=["outputs"],
        )

        log_content = (
            f"=== EXIT CODE: {res.exit_code} (timed_out={res.timed_out}, device={res.locked_device_id}) ===\n"
            f"--- STDOUT ---\n{res.stdout}\n--- STDERR ---\n{res.stderr}\n"
        )
        (verifier_dir / "verify_stdout.log").write_text(log_content, encoding="utf-8")

        rw_file = bundle_dir / "outputs" / "reward.json"
        if rw_file.is_file():
            raw = json.loads(rw_file.read_text(encoding="utf-8"))
            _attach_device(raw, runtime.config, bundle_dir, res)
            stages = {"anti_hack_passed": True, **raw.get("stages", {})}
            if raw.get("environment_error"):
                stages["environment_passed"] = False
            raw["stages"] = stages
            reward_pkt = RewardPacket.from_dict(raw)
        else:
            diag = "Verifier timed out" if res.timed_out else (res.stderr.strip() or res.stdout.strip())
            info_file = bundle_dir / "outputs/device.json"
            info = json.loads(info_file.read_text()) if info_file.is_file() else {}
            reward_pkt = RewardPacket(
                passed=False,
                reward=0.0,
                stages={
                    "environment_passed": "error" not in info,
                    "anti_hack_passed": True,
                    "verifier_passed": False,
                    "compile_passed": False,
                    "correctness_passed": False,
                },
                metrics={},
                diagnostics=[diag or f"Verifier exited with code {res.exit_code}"],
            )

    (verifier_dir / "reward.json").write_text(
        json.dumps(reward_pkt.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return reward_pkt
