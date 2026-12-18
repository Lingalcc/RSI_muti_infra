"""LocalTargetRuntime: runs directly on the current Linux host (workstation or local server)."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from ibench.runtime.base import ExecResult, TargetRuntime, inject_kits_into_bundle
from ibench.runtime.device_lock import write_host_slot_runner


class LocalTargetRuntime(TargetRuntime):
    """Executes bundles locally using either ProcessSandbox or DockerSandbox."""

    def run_bundle(
        self,
        run_id: str,
        local_bundle_dir: Path,
        inner_cmd: list[str],
        need_device_lock: bool = True,
        timeout_sec: float = 180.0,
        extra_shared_mounts: list[str] | None = None,
        fetch_rel_paths: list[str] | None = None,
    ) -> ExecResult:
        runs_root = Path(self.config.work_root) / "runs"
        runs_root.mkdir(parents=True, exist_ok=True)
        exec_dir = runs_root / run_id
        if exec_dir.exists():
            shutil.rmtree(exec_dir, ignore_errors=True)
        shutil.copytree(local_bundle_dir, exec_dir, symlinks=False)

        inject_kits_into_bundle(exec_dir)
        runner_script = write_host_slot_runner(
            bundle_dir=exec_dir,
            config=self.config,
            plugin=self.plugin,
            inner_cmd=inner_cmd,
            need_device_lock=need_device_lock,
            timeout_sec=timeout_sec,
            extra_shared_mounts=extra_shared_mounts,
        )

        t0 = time.monotonic()
        try:
            completed = subprocess.run(
                [sys.executable, str(runner_script)],
                cwd=str(exec_dir),
                capture_output=True,
                text=True,
                timeout=timeout_sec + 30.0,
            )
            meta_file = exec_dir / "_runner_result.json"
            meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.is_file() else {}

            for rel in fetch_rel_paths or []:
                src = exec_dir / rel
                if src.exists():
                    dst = local_bundle_dir / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    if src.is_dir():
                        shutil.copytree(src, dst, dirs_exist_ok=True)
                    else:
                        shutil.copy2(src, dst)

            return ExecResult(
                exit_code=int(meta.get("exit_code", completed.returncode)),
                stdout=completed.stdout,
                stderr=completed.stderr,
                duration_sec=float(meta.get("duration_sec", time.monotonic() - t0)),
                timed_out=bool(meta.get("timed_out", False)),
                locked_device_id=meta.get("locked_device_id"),
            )
        finally:
            shutil.rmtree(exec_dir, ignore_errors=True)
