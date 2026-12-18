"""Orthogonal TargetRuntime abstractions ({Local, SSH} x {Process, Docker})."""

from __future__ import annotations

import shutil
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ibench.core.models import TargetConfig
from ibench.plugins.hardware import HardwarePlugin, get_hardware_plugin


@dataclass
class ExecResult:
    exit_code: int
    stdout: str
    stderr: str
    duration_sec: float
    timed_out: bool = False
    locked_device_id: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class TargetRuntime(ABC):
    """Unified execution runtime across local hosts, LAN Linux servers, and cloud instances."""

    def __init__(self, config: TargetConfig) -> None:
        config.validate()
        self.config = config
        self.plugin: HardwarePlugin = get_hardware_plugin(config.platform)

    @abstractmethod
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
        """Execute `inner_cmd` inside an isolated bundle on the target node and pull `fetch_rel_paths` back."""

    def probe_hardware(self, timeout_sec: float = 30.0) -> dict[str, Any]:
        """Run the hardware plugin's self-contained probe inside the target sandbox."""
        import json
        import tempfile
        import uuid

        with tempfile.TemporaryDirectory(prefix="ibench_probe_") as tmp:
            bundle = Path(tmp)
            (bundle / "_probe.py").write_text(self.plugin.probe_python_code(), encoding="utf-8")
            res = self.run_bundle(
                run_id=f"probe_{uuid.uuid4().hex[:8]}",
                local_bundle_dir=bundle,
                inner_cmd=[self.config.python_bin, "_probe.py"],
                need_device_lock=self.config.platform != "cpu_mock",
                timeout_sec=timeout_sec,
            )
            if res.exit_code != 0:
                return {
                    "ok": False,
                    "target_id": self.config.target_id,
                    "platform": self.config.platform,
                    "transport": self.config.transport,
                    "sandbox": self.config.sandbox,
                    "error": res.stderr.strip() or res.stdout.strip() or f"exit_code={res.exit_code}",
                }
            # Parse the last JSON line from stdout
            lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
            parsed: dict[str, Any] = {}
            for ln in reversed(lines):
                if ln.startswith("{") and ln.endswith("}"):
                    try:
                        parsed = json.loads(ln)
                        break
                    except Exception:
                        continue
            error = "" if parsed else "Probe produced no hardware information"
            if self.config.platform == "nvidia":
                from ibench.kits.device_check import validate_device
                try:
                    validate_device(parsed, self.config.expected_gpu)
                except RuntimeError as exc:
                    error = str(exc)
            return {
                "ok": not error,
                "error": error,
                "locked_device_id": res.locked_device_id,
                "target_id": self.config.target_id,
                "transport": self.config.transport,
                "sandbox": self.config.sandbox,
                "configured_devices": self.config.device_ids,
                "hardware": parsed,
            }


def inject_kits_into_bundle(bundle_dir: Path) -> None:
    """Embed lightweight `ibench.kits` into `bundle_dir/_ibench_runtime` so remote nodes need 0 installs."""
    kits_src = Path(__file__).resolve().parents[1] / "kits"
    dest_pkg = bundle_dir / "_ibench_runtime" / "ibench"
    dest_pkg.mkdir(parents=True, exist_ok=True)
    (dest_pkg / "__init__.py").write_text("", encoding="utf-8")
    shutil.copytree(kits_src, dest_pkg / "kits", dirs_exist_ok=True)
