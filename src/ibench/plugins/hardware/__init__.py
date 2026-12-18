"""Built-in hardware plugins registry."""

from ibench.plugins.hardware import ascend, cpu_mock, metax, nvidia  # noqa: F401
from ibench.plugins.hardware.base import (
    HardwarePlugin,
    get_hardware_plugin,
    list_hardware_plugins,
    register_hardware_plugin,
)

__all__ = [
    "HardwarePlugin",
    "get_hardware_plugin",
    "list_hardware_plugins",
    "register_hardware_plugin",
]
