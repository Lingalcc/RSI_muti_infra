"""Shared checks for the probe and the worker actually assigned by the slot runner."""

import os
import re


def validate_device(info, expected="", min_vram_mb=0):
    if not info.get("accelerator_available"):
        raise RuntimeError("CUDA unavailable in the worker Python environment")
    name = info.get("device_name", "")
    if expected and not re.search(r"\b" + re.escape(expected) + r"\b", name, re.I):
        raise RuntimeError(f"Expected {expected}, got {name}")
    if expected.upper() == "RTX 4090" and "laptop" in name.lower():
        raise RuntimeError(f"Expected desktop RTX 4090, got {name}")
    if (info.get("vram_total_mb") or 0) < min_vram_mb:
        raise RuntimeError(f"Insufficient VRAM for {min_vram_mb} MiB")


def cuda_info():
    import torch

    if not torch.version.cuda or not torch.cuda.is_available():
        raise RuntimeError("NVIDIA CUDA runtime required")
    props = torch.cuda.get_device_properties(0)
    torch.ones(1, device="cuda").add_(1)
    torch.cuda.synchronize()
    info = dict(
        accelerator_available=True,
        device_name=props.name,
        vram_total_mb=props.total_memory // 2**20,
        actual_backend="cuda",
        compute_capability=f"{props.major}.{props.minor}",
        cuda_version=torch.version.cuda,
        torch_version=torch.__version__,
        device_uuid=str(getattr(props, "uuid", "")),
    )
    validate_device(info, os.getenv("IBENCH_EXPECTED_GPU", ""), int(os.getenv("IBENCH_MIN_VRAM_MB", "0")))
    return info


if __name__ == "__main__":
    import json
    import runpy
    import sys
    from pathlib import Path

    out = Path("outputs")
    out.mkdir(exist_ok=True)
    os.environ["IBENCH_MIN_VRAM_MB"] = sys.argv.pop(1)
    try:
        info = cuda_info()
    except Exception as error:
        (out / "device.json").write_text(json.dumps({"error": str(error)}))
        raise
    (out / "device.json").write_text(json.dumps(info))
    sys.argv.pop(0)
    sys.path.insert(0, str(Path(sys.argv[0]).resolve().parent))
    runpy.run_path(sys.argv[0], run_name="__main__")
