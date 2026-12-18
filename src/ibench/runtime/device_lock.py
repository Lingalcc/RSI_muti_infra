"""Host-side single-device `flock` allocator and Process/Docker sandbox launcher generator.

Generates a zero-dependency Python runner (`_host_slot_runner.py`) placed inside each
evaluation bundle. Because it runs on the target host (whether local or over SSH):
1. Multi-card pools (`device_ids = [0, 1, ...]`) automatically schedule onto the first
   unlocked accelerator via Linux kernel `fcntl.flock` (auto-released even on crash).
2. Both `ProcessSandbox` (host venv/conda + process-group SIGKILL timeout) and
   `DockerSandbox` (`docker run --rm` + device passthrough + read-only shared volume mounts)
   work identically across local workstations, LAN Linux servers, and cloud instances.
"""

from __future__ import annotations

import json
import shlex
import textwrap
from pathlib import Path

from ibench.core.models import TargetConfig
from ibench.plugins.hardware.base import HardwarePlugin


def normalize_mount_spec(mount: str, force_readonly: bool = False) -> str:
    """Normalize `/root/data` or `/host:/container[:ro]` into a valid Docker `-v` spec."""
    parts = mount.split(":")
    if len(parts) == 1:
        p = parts[0]
        return f"{p}:{p}:ro" if force_readonly else f"{p}:{p}"
    if len(parts) == 2 and force_readonly:
        return f"{parts[0]}:{parts[1]}:ro"
    return mount


def write_host_slot_runner(
    bundle_dir: Path,
    config: TargetConfig,
    plugin: HardwarePlugin,
    inner_cmd: list[str],
    need_device_lock: bool,
    timeout_sec: float,
    extra_shared_mounts: list[str] | None = None,
) -> Path:
    """Write `_host_slot_runner.py` and `_runner_spec.json` into `bundle_dir`."""
    all_mounts: list[str] = []
    for m in config.shared_mounts:
        all_mounts.append(normalize_mount_spec(m, force_readonly=False))
    for m in extra_shared_mounts or []:
        m_norm = normalize_mount_spec(m, force_readonly=True)
        if m_norm not in all_mounts:
            all_mounts.append(m_norm)

    device_docker_map: dict[str, list[str]] = {
        str(did): plugin.docker_device_args(did) for did in config.device_ids
    }
    device_docker_map["none"] = plugin.docker_device_args(None)

    shell_cmd_str = " ".join(shlex.quote(part) for part in inner_cmd)
    if config.env_init_cmds:
        chained = " && ".join([*config.env_init_cmds, shell_cmd_str])
    else:
        chained = shell_cmd_str

    spec = {
        "sandbox": config.sandbox,
        "platform": config.platform,
        "expected_gpu": config.expected_gpu,
        "work_root": config.work_root,
        "device_ids": list(config.device_ids),
        "device_visibility_env": plugin.device_visibility_env,
        "need_device_lock": bool(need_device_lock),
        "timeout_sec": float(timeout_sec),
        "chained_shell_cmd": chained,
        "docker_image": config.docker_image,
        "docker_extra_args": list(config.docker_extra_args),
        "docker_mounts": all_mounts,
        "device_docker_map": device_docker_map,
        "peak_tflops": config.peak_tflops,
        "peak_mem_bw_gbps": config.peak_mem_bw_gbps,
    }
    (bundle_dir / "_runner_spec.json").write_text(
        json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    runner_code = textwrap.dedent(
        """\
        #!/usr/bin/env python3
        import fcntl
        import json
        import os
        import signal
        import subprocess
        import sys
        import time
        import uuid
        from pathlib import Path

        def acquire_slot(lock_dir: Path, platform: str, device_ids: list[int]):
            lock_dir.mkdir(parents=True, exist_ok=True)
            deadline = time.monotonic() + 600.0
            while True:
                for did in device_ids:
                    lock_file = lock_dir / f"{platform}_dev_{did}.lock"
                    fd = os.open(str(lock_file), os.O_CREAT | os.O_RDWR, 0o666)
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        return fd, did
                    except BlockingIOError:
                        os.close(fd)
                if time.monotonic() > deadline:
                    raise TimeoutError("Timed out waiting for a free hardware device lock")
                time.sleep(0.2)

        def main() -> int:
            bundle_dir = Path(__file__).resolve().parent
            spec = json.loads((bundle_dir / "_runner_spec.json").read_text(encoding="utf-8"))
            lock_fd = None
            chosen_device = None
            t0 = time.monotonic()
            timed_out = False
            exit_code = 1
            stdout_str = ""
            stderr_str = ""

            try:
                if spec["need_device_lock"]:
                    lock_dir = Path(spec["work_root"]) / "locks"
                    lock_fd, chosen_device = acquire_slot(
                        lock_dir, spec["platform"], spec["device_ids"]
                    )

                runtime_py = str(bundle_dir / "_ibench_runtime")
                common_env = {
                    "IBENCH_PLATFORM": spec["platform"],
                    "IBENCH_EXPECTED_GPU": spec["expected_gpu"],
                    "IBENCH_PEAK_TFLOPS": str(spec.get("peak_tflops", 0.0)),
                    "IBENCH_PEAK_MEM_BW_GBPS": str(spec.get("peak_mem_bw_gbps", 0.0)),
                }

                if spec["sandbox"] == "process":
                    env = os.environ.copy()
                    env.update(common_env)
                    old_pp = env.get("PYTHONPATH", "")
                    env["PYTHONPATH"] = f"{runtime_py}:{old_pp}" if old_pp else runtime_py
                    if chosen_device is not None:
                        env[spec["device_visibility_env"]] = str(chosen_device)

                    proc = subprocess.Popen(
                        ["bash", "-lc", spec["chained_shell_cmd"]],
                        cwd=str(bundle_dir),
                        env=env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        start_new_session=True,
                    )
                    try:
                        stdout_str, stderr_str = proc.communicate(timeout=spec["timeout_sec"])
                        exit_code = proc.returncode
                    except subprocess.TimeoutExpired:
                        timed_out = True
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        stdout_str, stderr_str = proc.communicate()
                        exit_code = 124

                elif spec["sandbox"] == "docker":
                    cname = f"ibench_{uuid.uuid4().hex[:12]}"
                    dev_key = str(chosen_device) if chosen_device is not None else "none"
                    dev_flags = spec["device_docker_map"].get(dev_key, [])
                    docker_cmd = [
                        "docker", "run", "--rm", "--init",
                        "--name", cname,
                        "-w", "/eval_bundle",
                        "-v", f"{bundle_dir}:/eval_bundle",
                        "-e", "PYTHONPATH=/eval_bundle/_ibench_runtime",
                    ]
                    for k, v in common_env.items():
                        docker_cmd.extend(["-e", f"{k}={v}"])
                    for m in spec["docker_mounts"]:
                        host_path = m.split(":")[0]
                        if Path(host_path).exists():
                            docker_cmd.extend(["-v", m])
                    docker_cmd.extend(dev_flags)
                    docker_cmd.extend(spec["docker_extra_args"])
                    docker_cmd.append(spec["docker_image"])
                    docker_cmd.extend(["bash", "-lc", spec["chained_shell_cmd"]])

                    proc = subprocess.Popen(
                        docker_cmd,
                        cwd=str(bundle_dir),
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        start_new_session=True,
                    )
                    try:
                        stdout_str, stderr_str = proc.communicate(timeout=spec["timeout_sec"])
                        exit_code = proc.returncode
                    except subprocess.TimeoutExpired:
                        timed_out = True
                        subprocess.run(["docker", "rm", "-f", cname], capture_output=True)
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        stdout_str, stderr_str = proc.communicate()
                        exit_code = 124
            finally:
                if lock_fd is not None:
                    try:
                        fcntl.flock(lock_fd, fcntl.LOCK_UN)
                    finally:
                        os.close(lock_fd)

            meta = {
                "exit_code": exit_code,
                "timed_out": timed_out,
                "duration_sec": round(time.monotonic() - t0, 4),
                "locked_device_id": chosen_device,
            }
            (bundle_dir / "_runner_result.json").write_text(json.dumps(meta), encoding="utf-8")
            if stdout_str:
                sys.stdout.write(stdout_str)
            if stderr_str:
                sys.stderr.write(stderr_str)
            return exit_code

        if __name__ == "__main__":
            raise SystemExit(main())
        """
    )
    runner_path = bundle_dir / "_host_slot_runner.py"
    runner_path.write_text(runner_code, encoding="utf-8")
    runner_path.chmod(0o755)
    return runner_path
