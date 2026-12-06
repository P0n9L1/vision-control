"""OS backend factory and exports."""

from __future__ import annotations

import sys

from vision.os_backend.base import MonitorInfo, OSBackend, WindowInfo
from vision.os_backend.hyprland import HyprlandBackend, find_ydotool_socket
from vision.os_backend.mock import MockOSBackend
from vision.os_backend.windows import WindowsBackend


def create_os_backend(dry_run: bool = False, force_mock: bool = False) -> OSBackend:
    if force_mock:
        return MockOSBackend()
    if sys.platform == "win32":
        win = WindowsBackend(dry_run=dry_run)
        if win.is_available():
            return win
    hypr = HyprlandBackend(dry_run=dry_run)
    if hypr.is_available():
        return hypr
    return MockOSBackend()


__all__ = [
    "HyprlandBackend",
    "MockOSBackend",
    "MonitorInfo",
    "OSBackend",
    "WindowInfo",
    "WindowsBackend",
    "create_os_backend",
    "find_ydotool_socket",
]
