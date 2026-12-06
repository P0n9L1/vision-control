"""Abstract OS window/cursor backend interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class MonitorInfo:
    id: int
    name: str
    x: int
    y: int
    width: int
    height: int
    scale: float = 1.0
    focused: bool = True
    active_workspace_id: int = 1

    @property
    def logical_width(self) -> int:
        return max(1, int(round(self.width / self.scale)))

    @property
    def logical_height(self) -> int:
        return max(1, int(round(self.height / self.scale)))


@dataclass(frozen=True)
class WindowInfo:
    address: str
    title: str
    app_class: str
    x: int
    y: int
    width: int
    height: int
    workspace_id: int
    focused: bool = False
    floating: bool = False
    mapped: bool = True
    monitor_id: int = 0
    focus_history_id: int = 999

    @property
    def right(self) -> int:
        return self.x + self.width

    @property
    def bottom(self) -> int:
        return self.y + self.height

    @property
    def center(self) -> tuple[float, float]:
        return (self.x + self.width / 2.0, self.y + self.height / 2.0)

    @property
    def area(self) -> int:
        return max(0, self.width) * max(0, self.height)

    def contains(self, px: float, py: float) -> bool:
        return self.x <= px <= self.right and self.y <= py <= self.bottom

    def distance_to_point(self, px: float, py: float) -> float:
        """Euclidean distance from point to window rectangle (0.0 if inside)."""
        dx = max(self.x - px, 0.0, px - self.right)
        dy = max(self.y - py, 0.0, py - self.bottom)
        return math.hypot(dx, dy)


class OSBackend(ABC):
    """Cross-platform interface for querying windows and executing actions."""

    @abstractmethod
    def get_monitors(self) -> list[MonitorInfo]:
        """Return all connected monitors."""

    @abstractmethod
    def get_windows(self, active_workspace_only: bool = True) -> list[WindowInfo]:
        """Return open windows, ordered with top-most floating windows first."""

    @abstractmethod
    def get_cursor_position(self) -> tuple[float, float] | None:
        """Return current global cursor position (x, y) if available."""

    @abstractmethod
    def focus_window(self, window: WindowInfo) -> bool:
        """Bring focus to the specified window."""

    @abstractmethod
    def minimize_window(self, window: WindowInfo) -> bool:
        """Minimize/hide the specified window."""

    @abstractmethod
    def restore_minimized(self) -> bool:
        """Toggle/restore minimized windows."""

    @abstractmethod
    def close_window(self, window: WindowInfo) -> bool:
        """Gracefully close the specified window."""

    @abstractmethod
    def toggle_fullscreen(self, window: WindowInfo) -> bool:
        """Toggle fullscreen state of the specified window."""

    @abstractmethod
    def move_cursor(self, x: int, y: int) -> bool:
        """Move pointer to global logical coordinates (x, y)."""

    @abstractmethod
    def click(self, button: str = "left", double: bool = False) -> bool:
        """Simulate a mouse click."""

    @abstractmethod
    def scroll(self, delta_y: int) -> bool:
        """Simulate vertical scroll (positive = up, negative = down)."""

    @abstractmethod
    def switch_workspace(self, delta: int) -> bool:
        """Switch workspace relative to current (+1 next, -1 prev)."""

    def ensure_fullscreen_by_title(self, title_prefix: str) -> bool:
        """Ensure an open window matching title_prefix is truly fullscreened."""
        return False

    def set_window_topmost_by_title(self, title_prefix: str, topmost: bool) -> bool:
        """Keep or release an own UI window matching title_prefix above other windows."""
        return False

    def move_window(self, window: WindowInfo, x: int, y: int) -> bool:
        """Move window to global logical coordinates (x, y)."""
        return False

    def snap_window_half(
        self,
        window: WindowInfo,
        side: str,
        monitor: MonitorInfo | None = None,
    ) -> bool:
        """Toggle snapping window to 'left' or 'right' half of the monitor (or restore prior state)."""
        return False

    def toggle_maximize(self, window: WindowInfo) -> bool:
        """Toggle maximize or fullscreen state of the specified window."""
        return self.toggle_fullscreen(window)

    def get_primary_monitor(self) -> MonitorInfo:
        monitors = self.get_monitors()
        if not monitors:
            return MonitorInfo(id=0, name="default", x=0, y=0, width=1920, height=1080)
        for mon in monitors:
            if mon.focused:
                return mon
        return monitors[0]
