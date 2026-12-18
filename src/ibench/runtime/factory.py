"""Target configuration loader (`targets.toml`) and TargetRuntime factory."""

from __future__ import annotations

import tomllib
from pathlib import Path

from ibench.core.models import TargetConfig
from ibench.runtime.base import TargetRuntime
from ibench.runtime.local import LocalTargetRuntime
from ibench.runtime.ssh import SSHTargetRuntime


def load_targets_config(toml_path: Path) -> dict[str, TargetConfig]:
    """Parse `targets.toml` into validated `TargetConfig` entries."""
    toml_path = toml_path.resolve()
    if not toml_path.is_file():
        raise FileNotFoundError(f"Targets config file not found: {toml_path}")

    with toml_path.open("rb") as f:
        raw = tomllib.load(f)

    targets_sec = raw.get("targets", {})
    configs: dict[str, TargetConfig] = {}
    for tid, cfg in targets_sec.items():
        tc = TargetConfig(
            target_id=tid,
            platform=str(cfg.get("platform", "cpu_mock")),
            expected_gpu=str(cfg.get("expected_gpu", "")),
            arch=str(cfg.get("arch", "generic")),
            description=str(cfg.get("description", "")),
            transport=str(cfg.get("transport", "local")),
            ssh_host=str(cfg.get("ssh_host", "")),
            ssh_port=int(cfg.get("ssh_port", 22)),
            ssh_user=str(cfg.get("ssh_user", "")),
            ssh_key_path=str(cfg.get("ssh_key_path", "")),
            ssh_extra_args=[str(x) for x in cfg.get("ssh_extra_args", [])],
            sandbox=str(cfg.get("sandbox", "process")),
            python_bin=str(cfg.get("python_bin", "python3")),
            docker_image=str(cfg.get("docker_image", "")),
            docker_extra_args=[str(x) for x in cfg.get("docker_extra_args", [])],
            env_init_cmds=[str(x) for x in cfg.get("env_init_cmds", [])],
            work_root=str(cfg.get("work_root", "/tmp/ibench_worker")),
            device_ids=[int(x) for x in cfg.get("device_ids", [0])],
            shared_mounts=[str(x) for x in cfg.get("shared_mounts", [])],
            vram_mb=int(cfg.get("vram_mb", 0)),
            peak_tflops=float(cfg.get("peak_tflops", 0.0)),
            peak_mem_bw_gbps=float(cfg.get("peak_mem_bw_gbps", 0.0)),
        )
        tc.validate()
        configs[tid] = tc
    return configs


def create_target_runtime(config: TargetConfig) -> TargetRuntime:
    config.validate()
    if config.transport == "local":
        return LocalTargetRuntime(config)
    if config.transport == "ssh":
        return SSHTargetRuntime(config)
    raise ValueError(f"Unsupported transport: {config.transport}")
