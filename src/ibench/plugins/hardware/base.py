"""Hardware plugin base interface and registry (Layer 2 Hardware Target Plugins)."""

from __future__ import annotations

from abc import ABC, abstractmethod


class HardwarePlugin(ABC):
    """Thin hardware platform adapter decoupling core scheduling from vendor toolchains."""

    platform_name: str = "base"
    device_visibility_env: str = "IBENCH_VISIBLE_DEVICES"

    @abstractmethod
    def docker_device_args(self, device_id: int | None) -> list[str]:
        """Return `docker run` flags needed to expose `device_id` inside a container."""

    @abstractmethod
    def probe_python_code(self) -> str:
        """Return a self-contained Python snippet executed on the target sandbox to output hardware JSON."""


_HARDWARE_REGISTRY: dict[str, HardwarePlugin] = {}


def register_hardware_plugin(plugin_cls: type[HardwarePlugin]) -> type[HardwarePlugin]:
    instance = plugin_cls()
    _HARDWARE_REGISTRY[instance.platform_name] = instance
    return plugin_cls


def get_hardware_plugin(platform_name: str) -> HardwarePlugin:
    if platform_name not in _HARDWARE_REGISTRY:
        available = ", ".join(sorted(_HARDWARE_REGISTRY))
        raise KeyError(f"Unknown hardware platform '{platform_name}'. Available plugins: {available}")
    return _HARDWARE_REGISTRY[platform_name]


def list_hardware_plugins() -> list[str]:
    return sorted(_HARDWARE_REGISTRY.keys())
