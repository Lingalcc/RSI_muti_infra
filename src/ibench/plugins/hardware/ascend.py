"""Huawei Ascend (昇腾 CANN) NPU hardware plugin skeleton — ready for progressive CANN/AscendC adaptation."""

from __future__ import annotations

import textwrap

from ibench.plugins.hardware.base import HardwarePlugin, register_hardware_plugin


@register_hardware_plugin
class AscendHardwarePlugin(HardwarePlugin):
    platform_name = "ascend"
    device_visibility_env = "ASCEND_RT_VISIBLE_DEVICES"

    def docker_device_args(self, device_id: int | None) -> list[str]:
        if device_id is None:
            return []
        return [
            f"--device=/dev/davinci{device_id}",
            "--device=/dev/davinci_manager",
            "--device=/dev/devmm_svm",
            "--device=/dev/hisi_hdc",
            "-e",
            f"ASCEND_RT_VISIBLE_DEVICES={device_id}",
        ]

    def probe_python_code(self) -> str:
        return textwrap.dedent(
            """
            import json, os, shutil, subprocess, sys
            info = {
                "platform": "ascend",
                "python_version": sys.version.split()[0],
                "ascend_toolkit_home": os.environ.get("ASCEND_TOOLKIT_HOME"),
                "bisheng_available": shutil.which("bisheng") is not None,
                "accelerator_available": False,
                "device_name": "Huawei Ascend NPU",
                "torch_version": None,
                "torch_npu_version": None,
            }
            smi = shutil.which("npu-smi")
            if smi:
                try:
                    out = subprocess.check_output([smi, "info", "-l"], text=True, timeout=5).strip()
                    info["npu_smi_summary"] = " | ".join(line.strip() for line in out.splitlines()[:4])
                except Exception:
                    pass
            try:
                import torch
                import torch_npu
                info["torch_version"] = torch.__version__
                info["torch_npu_version"] = getattr(torch_npu, "__version__", "installed")
                if torch.npu.is_available():
                    info["accelerator_available"] = True
                    info["device_name"] = torch.npu.get_device_name(0)
            except Exception:
                pass
            print(json.dumps(info))
            """
        ).strip()
