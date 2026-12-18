"""CPU / Mock hardware plugin for local development, CI, and framework verification."""

from __future__ import annotations

import textwrap

from ibench.plugins.hardware.base import HardwarePlugin, register_hardware_plugin


@register_hardware_plugin
class CPUMockHardwarePlugin(HardwarePlugin):
    platform_name = "cpu_mock"
    device_visibility_env = "IBENCH_MOCK_VISIBLE_DEVICES"

    def docker_device_args(self, device_id: int | None) -> list[str]:
        if device_id is None:
            return []
        return ["-e", f"{self.device_visibility_env}={device_id}"]

    def probe_python_code(self) -> str:
        return textwrap.dedent(
            """
            import json, os, platform, sys
            info = {
                "platform": "cpu_mock",
                "device_name": platform.processor() or platform.machine() or "Generic CPU",
                "arch": platform.machine(),
                "python_version": sys.version.split()[0],
                "cpu_count": os.cpu_count() or 1,
                "accelerator_available": False,
            }
            try:
                import torch
                info["torch_version"] = torch.__version__
            except Exception:
                info["torch_version"] = None
            print(json.dumps(info))
            """
        ).strip()
