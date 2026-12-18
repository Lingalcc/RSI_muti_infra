"""NVIDIA GPU hardware plugin (CUDA / Triton / PyTorch Extension)."""

from __future__ import annotations

import textwrap

from ibench.plugins.hardware.base import HardwarePlugin, register_hardware_plugin


@register_hardware_plugin
class NvidiaHardwarePlugin(HardwarePlugin):
    platform_name = "nvidia"
    device_visibility_env = "CUDA_VISIBLE_DEVICES"

    def docker_device_args(self, device_id: int | None) -> list[str]:
        if device_id is None:
            return []
        return [
            "--gpus",
            f"device={device_id}",
            "-e",
            "CUDA_VISIBLE_DEVICES=0",
        ]

    def probe_python_code(self) -> str:
        return textwrap.dedent(
            """
            import json, shutil, subprocess, sys
            info = {
                "platform": "nvidia",
                "python_version": sys.version.split()[0],
                "accelerator_available": False,
                "device_name": "Unknown NVIDIA GPU",
                "compute_capability": None,
                "vram_total_mb": None,
                "cuda_version": None,
                "torch_version": None,
                "triton_version": None,
                "nvcc_available": shutil.which("nvcc") is not None,
            }
            for smi in [shutil.which("nvidia-smi"), "/usr/lib/wsl/lib/nvidia-smi"]:
                if smi:
                    try:
                        out = subprocess.check_output(
                            [smi, "--query-gpu=name,compute_cap,memory.total,driver_version", "--format=csv,noheader,nounits"],
                            text=True, timeout=5
                        ).strip().splitlines()
                        if out:
                            parts = [x.strip() for x in out[0].split(",")]
                            info["device_name"] = parts[0]
                            info["compute_capability"] = parts[1] if len(parts) > 1 else None
                            info["vram_total_mb"] = int(float(parts[2])) if len(parts) > 2 else None
                            info["driver_version"] = parts[3] if len(parts) > 3 else None
                            info["nvidia_smi_visible"] = True
                            break
                    except Exception:
                        pass
            try:
                import torch
                info["torch_version"] = torch.__version__
                info["cuda_version"] = getattr(torch.version, "cuda", None)
                if torch.version.cuda and torch.cuda.is_available():
                    info["accelerator_available"] = True
                    props = torch.cuda.get_device_properties(0)
                    info["device_name"] = props.name
                    info["compute_capability"] = f"{props.major}.{props.minor}"
                    info["vram_total_mb"] = int(props.total_memory // (1024 * 1024))
                    info["multi_processor_count"] = props.multi_processor_count
            except Exception:
                pass
            try:
                import triton
                info["triton_version"] = getattr(triton, "__version__", "installed")
            except Exception:
                pass
            print(json.dumps(info))
            """
        ).strip()
