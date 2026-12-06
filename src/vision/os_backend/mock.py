"""In-memory mock OS backend for unit tests and offline dry-runs."""

from __future__ import annotations

from dataclasses import replace

from vision.os_backend.base import MonitorInfo, OSBackend, WindowInfo


class MockOSBackend(OSBackend):
    """Simulates a tiled + floating desktop environment."""

    def __init__(
        self,
        monitors: list[MonitorInfo] | None = None,
        windows: list[WindowInfo] | None = None,
    ) -> None:
        self._monitors = monitors or [
            MonitorInfo(id=0, name="MOCK-1", x=0, y=0, width=1920, height=1080, active_workspace_id=1)
        ]
        self._windows = windows if windows is not None else [
            WindowInfo("0x1", "Firefox", "firefox", 10, 40, 940, 1030, workspace_id=1, focused=True),
            WindowInfo("0x2", "Terminal", "kitty", 960, 40, 950, 510, workspace_id=1, focused=False),
            WindowInfo("0x3", "Editor", "code", 960, 560, 950, 510, workspace_id=1, focused=False),
        ]
        self._minimized: list[WindowInfo] = []
        self._snap_state: dict[str, tuple[str, int, int, int, int, bool]] = {}
        self.cursor: tuple[float, float] = (960.0, 540.0)
        self.actions_log: list[str] = []

    def get_monitors(self) -> list[MonitorInfo]:
        return list(self._monitors)

    def get_windows(self, active_workspace_only: bool = True) -> list[WindowInfo]:
        if not active_workspace_only:
            wins = list(self._windows)
        else:
            active_ids = {m.active_workspace_id for m in self._monitors}
            wins = [w for w in self._windows if w.workspace_id in active_ids]
        return sorted(wins, key=lambda w: (not w.focused, not w.floating, w.focus_history_id))

    def get_cursor_position(self) -> tuple[float, float] | None:
        return self.cursor

    def focus_window(self, window: WindowInfo) -> bool:
        self._windows = [replace(w, focused=(w.address == window.address)) for w in self._windows]
        self.actions_log.append(f"focus:{window.address}")
        return True

    def minimize_window(self, window: WindowInfo) -> bool:
        self._windows = [w for w in self._windows if w.address != window.address]
        self._minimized.append(window)
        self.actions_log.append(f"minimize:{window.address}")
        return True

    def restore_minimized(self) -> bool:
        if self._minimized:
            self._windows.extend(self._minimized)
            self._minimized.clear()
        self.actions_log.append("restore_minimized")
        return True

    def close_window(self, window: WindowInfo) -> bool:
        self._snap_state.pop(window.address, None)
        self._windows = [w for w in self._windows if w.address != window.address]
        self.actions_log.append(f"close:{window.address}")
        return True

    def toggle_fullscreen(self, window: WindowInfo) -> bool:
        self._snap_state.pop(window.address, None)
        self.actions_log.append(f"fullscreen:{window.address}")
        return True

    def move_window(self, window: WindowInfo, x: int, y: int) -> bool:
        self._snap_state.pop(window.address, None)
        self._windows = [
            replace(w, x=int(x), y=int(y), floating=True) if w.address == window.address else w
            for w in self._windows
        ]
        self.actions_log.append(f"move:{window.address}:{int(x)},{int(y)}")
        return True

    def snap_window_half(
        self,
        window: WindowInfo,
        side: str,
        monitor: MonitorInfo | None = None,
    ) -> bool:
        prev = self._snap_state.get(window.address)
        if prev is not None and prev[0] == side:
            _, orig_x, orig_y, orig_w, orig_h, orig_floating = self._snap_state.pop(window.address)
            self._windows = [
                replace(
                    w,
                    x=orig_x,
                    y=orig_y,
                    width=orig_w,
                    height=orig_h,
                    floating=orig_floating,
                    focused=True,
                )
                if w.address == window.address
                else replace(w, focused=False)
                for w in self._windows
            ]
            self.actions_log.append(f"unsnap:{window.address}:{side}")
            return True

        next_state = (
            (side, prev[1], prev[2], prev[3], prev[4], prev[5])
            if prev is not None
            else (side, window.x, window.y, window.width, window.height, window.floating)
        )
        mon = monitor or self.get_primary_monitor()
        hw = max(100, mon.logical_width // 2)
        tx = mon.x if side == "left" else mon.x + hw
        self._windows = [
            replace(
                w,
                x=tx,
                y=mon.y,
                width=hw,
                height=mon.logical_height,
                floating=True,
                focused=True,
            )
            if w.address == window.address
            else replace(w, focused=False)
            for w in self._windows
        ]
        self._snap_state[window.address] = next_state
        self.actions_log.append(f"snap:{window.address}:{side}")
        return True

    def move_cursor(self, x: int, y: int) -> bool:
        self.cursor = (float(x), float(y))
        self.actions_log.append(f"move_cursor:{x},{y}")
        return True

    def click(self, button: str = "left", double: bool = False) -> bool:
        self.actions_log.append(f"click:{button}:double={double}")
        return True

    def scroll(self, delta_y: int) -> bool:
        self.actions_log.append(f"scroll:{delta_y}")
        return True

    def switch_workspace(self, delta: int) -> bool:
        self.actions_log.append(f"workspace:{delta:+d}")
        return True
