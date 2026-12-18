"""MetaX (沐曦 MACA) GPU hardware plugin skeleton — ready for progressive MACA adaptation."""

from __future__ import annotations

import textwrap

from ibench.plugins.hardware.base import HardwarePlugin, register_hardware_plugin


@register_hardware_plugin
class MetaXHardwarePlugin(HardwarePlugin):
    platform_name = "metax"
    device_visibility_env = "MACA_VISIBLE_DEVICES"

    def docker_device_args(self, device_id: int | None) -> list[str]:
        if device_id is None:
            return []
        return [
            "--device=/dev/mxcd",
            "--device=/dev/dri",
            "-e",
            f"MACA_VISIBLE_DEVICES={device_id}",
            "-e",
            f"CUDA_VISIBLE_DEVICES={device_id}",
        ]

    def probe_python_code(self) -> str:
        return textwrap.dedent(
            """
            import json, os, shutil, subprocess, sys
            info = {
                "platform": "metax",
                "python_version": sys.version.split()[0],
                "maca_path": os.environ.get("MACA_PATH", "/opt/maca"),
                "mxcc_available": shutil.which("mxcc") is not None,
                "accelerator_available": False,
                "device_name": "MetaX MACA GPU",
                "torch_version": None,
                "mctriton_version": None,
            }
            smi = shutil.which("mx-smi")
            if smi:
                try:
                    out = subprocess.check_output([smi, "-L"], text=True, timeout=5).strip()
                    info["mx_smi_summary"] = out.splitlines()[0] if out else ""
                except Exception:
                    pass
            try:
                import torch
                info["torch_version"] = torch.__version__
                if torch.cuda.is_available():
                    info["accelerator_available"] = True
                    info["device_name"] = torch.cuda.get_device_name(0)
            except Exception:
                pass
            try:
                import triton
                info["mctriton_version"] = getattr(triton, "__version__", "installed")
            except Exception:
                pass
            print(json.dumps(info))
            """
        ).strip()
