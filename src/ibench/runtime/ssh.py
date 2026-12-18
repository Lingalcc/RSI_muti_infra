"""SSHTargetRuntime: connects to LAN Linux bare-metal servers or Cloud container instances."""

from __future__ import annotations

import io
import json
import shlex
import subprocess
import tarfile
import time
from pathlib import Path

from ibench.runtime.base import ExecResult, TargetRuntime, inject_kits_into_bundle
from ibench.runtime.device_lock import write_host_slot_runner


class SSHTargetRuntime(TargetRuntime):
    """Executes bundles on remote SSH targets (supporting both DockerSandbox and ProcessSandbox).

    Uses pure OpenSSH + in-memory `tar.gz` streaming so target servers / minimal cloud
    containers do NOT even need `rsync` or any third-party daemon installed.
    """

    def _ssh_base_cmd(self) -> list[str]:
        cmd = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            "-p",
            str(self.config.ssh_port),
        ]
        if self.config.ssh_key_path:
            key = str(Path(self.config.ssh_key_path).expanduser())
            cmd.extend(["-i", key])
        cmd.extend(self.config.ssh_extra_args)
        target = f"{self.config.ssh_user}@{self.config.ssh_host}" if self.config.ssh_user else self.config.ssh_host
        cmd.append(target)
        return cmd

    def _pack_tar_bytes(self, src_dir: Path) -> bytes:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            for item in sorted(src_dir.iterdir()):
                tf.add(item, arcname=item.name)
        return buf.getvalue()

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
        inject_kits_into_bundle(local_bundle_dir)
        write_host_slot_runner(
            bundle_dir=local_bundle_dir,
            config=self.config,
            plugin=self.plugin,
            inner_cmd=inner_cmd,
            need_device_lock=need_device_lock,
            timeout_sec=timeout_sec,
            extra_shared_mounts=extra_shared_mounts,
        )

        remote_exec_dir = f"{self.config.work_root.rstrip('/')}/runs/{run_id}"
        q_remote_dir = shlex.quote(remote_exec_dir)
        tar_payload = self._pack_tar_bytes(local_bundle_dir)

        t0 = time.monotonic()
        try:
            # 1. Stream bundle archive and execute `_host_slot_runner.py` in a single SSH session
            remote_script = (
                f"mkdir -p {q_remote_dir} && "
                f"tar -xzf - -C {q_remote_dir} && "
                f"cd {q_remote_dir} && "
                f"python3 _host_slot_runner.py"
            )
            exec_proc = subprocess.run(
                [*self._ssh_base_cmd(), remote_script],
                input=tar_payload,
                capture_output=True,
                timeout=timeout_sec + 45.0,
            )
            stdout_str = exec_proc.stdout.decode("utf-8", errors="replace")
            stderr_str = exec_proc.stderr.decode("utf-8", errors="replace")

            # 2. Fetch `_runner_result.json` + requested artifacts via tar stream
            wanted = ["_runner_result.json", *(fetch_rel_paths or [])]
            q_wanted = " ".join(shlex.quote(p) for p in wanted)
            fetch_script = (
                f"cd {q_remote_dir} || exit 1; "
                f'set --; for f in {q_wanted}; do [ -e "$f" ] && set -- "$@" "$f"; done; '
                'if [ "$#" -gt 0 ]; then tar -czf - "$@"; fi'
            )
            fetch_proc = subprocess.run(
                [*self._ssh_base_cmd(), fetch_script],
                capture_output=True,
                timeout=30.0,
            )
            if fetch_proc.returncode == 0 and fetch_proc.stdout:
                with tarfile.open(fileobj=io.BytesIO(fetch_proc.stdout), mode="r:gz") as tf:
                    # Safe extraction check against path traversal
                    root_resolved = local_bundle_dir.resolve()
                    for member in tf.getmembers():
                        dest_path = (local_bundle_dir / member.name).resolve()
                        dest_path.relative_to(root_resolved)
                    tf.extractall(path=local_bundle_dir, filter="data")

            meta_file = local_bundle_dir / "_runner_result.json"
            meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.is_file() else {}
            return ExecResult(
                exit_code=int(meta.get("exit_code", exec_proc.returncode)),
                stdout=stdout_str,
                stderr=stderr_str,
                duration_sec=float(meta.get("duration_sec", time.monotonic() - t0)),
                timed_out=bool(meta.get("timed_out", False)),
                locked_device_id=meta.get("locked_device_id"),
            )
        finally:
            subprocess.run(
                [*self._ssh_base_cmd(), f"rm -rf {q_remote_dir}"],
                capture_output=True,
                timeout=15.0,
            )
