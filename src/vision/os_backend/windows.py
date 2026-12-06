"""Native Windows 10/11 OS backend via ctypes Win32 / DWM / SendInput APIs."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import sys
from typing import Any, Protocol

from vision.os_backend.base import MonitorInfo, OSBackend, WindowInfo


_WS_EX_TOOLWINDOW = 0x00000080
_SW_RESTORE = 9
_SW_MINIMIZE = 6
_SW_MAXIMIZE = 3
_SWP_NOSIZE = 0x0001
_SWP_NOMOVE = 0x0002
_SWP_NOZORDER = 0x0004
_SWP_NOACTIVATE = 0x0010
_HWND_TOPMOST = -1
_HWND_NOTOPMOST = -2
_WM_CLOSE = 0x0010
_DWMWA_EXTENDED_FRAME_BOUNDS = 9
_DWMWA_CLOAKED = 14

_SHELL_WINDOW_CLASSES: frozenset[str] = frozenset(
    {"Progman", "WorkerW", "Shell_TrayWnd", "Shell_SecondaryTrayWnd"}
)


@dataclass(frozen=True)
class RawWin32Monitor:
    id: int
    name: str
    x: int
    y: int
    width: int
    height: int
    work_x: int
    work_y: int
    work_width: int
    work_height: int
    focused: bool = False


@dataclass(frozen=True)
class RawWin32Window:
    hwnd: int
    title: str
    class_name: str
    x: int
    y: int
    width: int
    height: int
    visible: bool = True
    iconic: bool = False
    cloaked: bool = False
    ex_style: int = 0
    focused: bool = False
    monitor_id: int = 0


class Win32ApiProtocol(Protocol):
    def get_monitors(self) -> list[RawWin32Monitor]: ...
    def enum_windows(self) -> list[RawWin32Window]: ...
    def get_cursor_pos(self) -> tuple[float, float] | None: ...
    def is_window(self, hwnd: int) -> bool: ...
    def is_zoomed(self, hwnd: int) -> bool: ...
    def focus_window(self, hwnd: int) -> bool: ...
    def show_window(self, hwnd: int, cmd: int) -> bool: ...
    def set_window_pos(self, hwnd: int, insert_after: int, x: int, y: int, w: int, h: int, flags: int) -> bool: ...
    def post_close(self, hwnd: int) -> bool: ...
    def set_cursor_pos(self, x: int, y: int) -> bool: ...
    def send_mouse_click(self, button: str, double: bool) -> bool: ...
    def send_mouse_wheel(self, delta_y: int) -> bool: ...
    def switch_virtual_desktop(self, delta: int) -> bool: ...
    def find_window_by_title_prefix(self, prefix: str) -> int | None: ...


def _configure_win32_api_dlls(user32: Any, kernel32: Any, dwmapi: Any = None) -> None:
    """Configure 64-bit-safe ctypes argtypes/restype for Win32, DWM, and SendInput APIs."""
    c_hwnd = ctypes.c_void_p
    c_ptr = ctypes.c_void_p
    c_uint = ctypes.c_uint32
    c_dword = ctypes.c_uint32
    c_int = ctypes.c_int
    c_long = ctypes.c_long
    c_wparam = ctypes.c_size_t
    c_lparam = ctypes.c_ssize_t
    c_wstr = ctypes.c_wchar_p

    kernel32.GetCurrentThreadId.argtypes = []
    kernel32.GetCurrentThreadId.restype = c_dword

    if hasattr(user32, "SetProcessDpiAwarenessContext"):
        user32.SetProcessDpiAwarenessContext.argtypes = [c_ptr]
        user32.SetProcessDpiAwarenessContext.restype = c_int
    if hasattr(user32, "SetProcessDPIAware"):
        user32.SetProcessDPIAware.argtypes = []
        user32.SetProcessDPIAware.restype = c_int

    user32.EnumDisplayMonitors.argtypes = [c_ptr, c_ptr, c_ptr, c_lparam]
    user32.EnumDisplayMonitors.restype = c_int

    user32.GetMonitorInfoW.argtypes = [c_ptr, c_ptr]
    user32.GetMonitorInfoW.restype = c_int

    user32.GetWindowRect.argtypes = [c_hwnd, c_ptr]
    user32.GetWindowRect.restype = c_int

    user32.GetForegroundWindow.argtypes = []
    user32.GetForegroundWindow.restype = c_hwnd

    user32.EnumWindows.argtypes = [c_ptr, c_lparam]
    user32.EnumWindows.restype = c_int

    user32.IsWindowVisible.argtypes = [c_hwnd]
    user32.IsWindowVisible.restype = c_int

    user32.IsIconic.argtypes = [c_hwnd]
    user32.IsIconic.restype = c_int

    user32.GetWindowLongW.argtypes = [c_hwnd, c_int]
    user32.GetWindowLongW.restype = c_long

    if hasattr(user32, "InternalGetWindowText"):
        user32.InternalGetWindowText.argtypes = [c_hwnd, c_wstr, c_int]
        user32.InternalGetWindowText.restype = c_int

    user32.GetClassNameW.argtypes = [c_hwnd, c_wstr, c_int]
    user32.GetClassNameW.restype = c_int

    user32.MonitorFromWindow.argtypes = [c_hwnd, c_dword]
    user32.MonitorFromWindow.restype = c_ptr

    user32.GetCursorPos.argtypes = [c_ptr]
    user32.GetCursorPos.restype = c_int

    user32.IsWindow.argtypes = [c_hwnd]
    user32.IsWindow.restype = c_int

    user32.IsZoomed.argtypes = [c_hwnd]
    user32.IsZoomed.restype = c_int

    user32.BringWindowToTop.argtypes = [c_hwnd]
    user32.BringWindowToTop.restype = c_int

    user32.SetForegroundWindow.argtypes = [c_hwnd]
    user32.SetForegroundWindow.restype = c_int

    user32.GetWindowThreadProcessId.argtypes = [c_hwnd, c_ptr]
    user32.GetWindowThreadProcessId.restype = c_dword

    user32.AttachThreadInput.argtypes = [c_dword, c_dword, c_int]
    user32.AttachThreadInput.restype = c_int

    user32.ShowWindow.argtypes = [c_hwnd, c_int]
    user32.ShowWindow.restype = c_int

    user32.SetWindowPos.argtypes = [c_hwnd, c_hwnd, c_int, c_int, c_int, c_int, c_uint]
    user32.SetWindowPos.restype = c_int

    user32.PostMessageW.argtypes = [c_hwnd, c_uint, c_wparam, c_lparam]
    user32.PostMessageW.restype = c_int

    user32.SetCursorPos.argtypes = [c_int, c_int]
    user32.SetCursorPos.restype = c_int

    user32.SendInput.argtypes = [c_uint, c_ptr, c_int]
    user32.SendInput.restype = c_uint

    if dwmapi is not None:
        dwmapi.DwmGetWindowAttribute.argtypes = [c_hwnd, c_dword, c_ptr, c_dword]
        dwmapi.DwmGetWindowAttribute.restype = c_long


class _CtypesWin32Api:
    """Real Win32 / DWM / SendInput wrapper (only active on Windows)."""

    def __init__(self) -> None:
        if sys.platform != "win32":
            raise RuntimeError("_CtypesWin32Api can only be instantiated on Windows.")
        self._user32 = ctypes.WinDLL("user32", use_last_error=True)
        self._kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        try:
            self._dwmapi: Any = ctypes.WinDLL("dwmapi", use_last_error=True)
        except OSError:
            self._dwmapi = None
        _configure_win32_api_dlls(self._user32, self._kernel32, self._dwmapi)
        self._enable_dpi_awareness()

    def _enable_dpi_awareness(self) -> None:
        try:
            # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
            if hasattr(self._user32, "SetProcessDpiAwarenessContext"):
                if self._user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
                    return
        except Exception:
            pass
        try:
            if hasattr(self._user32, "SetProcessDPIAware"):
                self._user32.SetProcessDPIAware()
        except Exception:
            pass

    def get_monitors(self) -> list[RawWin32Monitor]:
        from ctypes import wintypes

        class MONITORINFOEXW(ctypes.Structure):
            _fields_ = [
                ("cbSize", wintypes.DWORD),
                ("rcMonitor", wintypes.RECT),
                ("rcWork", wintypes.RECT),
                ("dwFlags", wintypes.DWORD),
                ("szDevice", wintypes.WCHAR * 32),
            ]

        monitors: list[RawWin32Monitor] = []
        MonitorEnumProc = ctypes.WINFUNCTYPE(
            wintypes.BOOL,
            wintypes.HMONITOR,
            wintypes.HDC,
            ctypes.POINTER(wintypes.RECT),
            wintypes.LPARAM,
        )

        def _cb(hmon, _hdc, _lprc, _lparam) -> int:
            try:
                if not hmon:
                    return 1
                info = MONITORINFOEXW()
                info.cbSize = ctypes.sizeof(MONITORINFOEXW)
                if self._user32.GetMonitorInfoW(hmon, ctypes.byref(info)):
                    rc = info.rcMonitor
                    wk = info.rcWork
                    monitors.append(
                        RawWin32Monitor(
                            id=int(hmon),
                            name=str(info.szDevice or f"Monitor-{len(monitors)}"),
                            x=int(rc.left),
                            y=int(rc.top),
                            width=max(1, int(rc.right - rc.left)),
                            height=max(1, int(rc.bottom - rc.top)),
                            work_x=int(wk.left),
                            work_y=int(wk.top),
                            work_width=max(1, int(wk.right - wk.left)),
                            work_height=max(1, int(wk.bottom - wk.top)),
                            focused=bool(info.dwFlags & 1),
                        )
                    )
            except Exception:
                pass
            return 1

        self._user32.EnumDisplayMonitors(None, None, MonitorEnumProc(_cb), 0)
        return monitors

    def _window_rect(self, hwnd: int) -> tuple[int, int, int, int]:
        from ctypes import wintypes

        rc = wintypes.RECT()
        if self._dwmapi is not None:
            res = self._dwmapi.DwmGetWindowAttribute(
                hwnd,
                _DWMWA_EXTENDED_FRAME_BOUNDS,
                ctypes.byref(rc),
                ctypes.sizeof(rc),
            )
            if res == 0:
                return int(rc.left), int(rc.top), int(rc.right - rc.left), int(rc.bottom - rc.top)
        self._user32.GetWindowRect(hwnd, ctypes.byref(rc))
        return int(rc.left), int(rc.top), int(rc.right - rc.left), int(rc.bottom - rc.top)

    def _is_cloaked(self, hwnd: int) -> bool:
        if self._dwmapi is None:
            return False
        cloaked = ctypes.c_int(0)
        res = self._dwmapi.DwmGetWindowAttribute(
            hwnd,
            _DWMWA_CLOAKED,
            ctypes.byref(cloaked),
            ctypes.sizeof(cloaked),
        )
        return res == 0 and cloaked.value != 0

    def enum_windows(self) -> list[RawWin32Window]:
        from ctypes import wintypes

        fg_hwnd = int(self._user32.GetForegroundWindow() or 0)
        windows: list[RawWin32Window] = []
        EnumWindowsProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        def _cb(hwnd, _lparam) -> int:
            try:
                if not hwnd:
                    return 1
                ihwnd = int(hwnd)
                visible = bool(self._user32.IsWindowVisible(hwnd))
                if not visible:
                    return 1
                iconic = bool(self._user32.IsIconic(hwnd))
                cloaked = self._is_cloaked(hwnd)
                ex_style = int(self._user32.GetWindowLongW(hwnd, -20))

                # InternalGetWindowText reads kernel window title without sending synchronous WM_GETTEXT
                # (prevents same-process deadlock against tkinter's UI thread).
                title = ""
                if hasattr(self._user32, "InternalGetWindowText"):
                    title_buf = ctypes.create_unicode_buffer(512)
                    t_len = int(self._user32.InternalGetWindowText(hwnd, title_buf, 512) or 0)
                    if t_len > 0:
                        title = title_buf.value[:t_len]

                cls_buf = ctypes.create_unicode_buffer(256)
                self._user32.GetClassNameW(hwnd, cls_buf, 256)
                class_name = cls_buf.value

                x, y, w, h = self._window_rect(hwnd)
                hmon = int(self._user32.MonitorFromWindow(hwnd, 2) or 0)
                windows.append(
                    RawWin32Window(
                        hwnd=ihwnd,
                        title=title,
                        class_name=class_name,
                        x=x,
                        y=y,
                        width=w,
                        height=h,
                        visible=visible,
                        iconic=iconic,
                        cloaked=cloaked,
                        ex_style=ex_style,
                        focused=(ihwnd == fg_hwnd),
                        monitor_id=hmon,
                    )
                )
            except Exception:
                pass
            return 1

        self._user32.EnumWindows(EnumWindowsProc(_cb), 0)
        return windows

    def get_cursor_pos(self) -> tuple[float, float] | None:
        from ctypes import wintypes

        pt = wintypes.POINT()
        if self._user32.GetCursorPos(ctypes.byref(pt)):
            return float(pt.x), float(pt.y)
        return None

    def is_window(self, hwnd: int) -> bool:
        return bool(self._user32.IsWindow(hwnd))

    def is_zoomed(self, hwnd: int) -> bool:
        return bool(self._user32.IsZoomed(hwnd))

    def focus_window(self, hwnd: int) -> bool:
        if self._user32.IsIconic(hwnd):
            self._user32.ShowWindow(hwnd, _SW_RESTORE)
        self._user32.BringWindowToTop(hwnd)
        if self._user32.SetForegroundWindow(hwnd):
            return True
        fg = self._user32.GetForegroundWindow()
        cur_tid = self._kernel32.GetCurrentThreadId()
        fg_tid = self._user32.GetWindowThreadProcessId(fg, None) if fg else 0
        tgt_tid = self._user32.GetWindowThreadProcessId(hwnd, None)
        attached_fg = bool(fg_tid and fg_tid != cur_tid and self._user32.AttachThreadInput(cur_tid, fg_tid, True))
        attached_tgt = bool(tgt_tid and tgt_tid != cur_tid and self._user32.AttachThreadInput(cur_tid, tgt_tid, True))
        try:
            self._user32.BringWindowToTop(hwnd)
            return bool(self._user32.SetForegroundWindow(hwnd))
        finally:
            if attached_tgt:
                self._user32.AttachThreadInput(cur_tid, tgt_tid, False)
            if attached_fg:
                self._user32.AttachThreadInput(cur_tid, fg_tid, False)

    def show_window(self, hwnd: int, cmd: int) -> bool:
        self._user32.ShowWindow(hwnd, cmd)
        return True

    def set_window_pos(
        self, hwnd: int, insert_after: int, x: int, y: int, w: int, h: int, flags: int
    ) -> bool:
        from ctypes import wintypes

        return bool(
            self._user32.SetWindowPos(
                hwnd, wintypes.HWND(insert_after), int(x), int(y), int(w), int(h), flags
            )
        )

    def post_close(self, hwnd: int) -> bool:
        return bool(self._user32.PostMessageW(hwnd, _WM_CLOSE, 0, 0))

    def set_cursor_pos(self, x: int, y: int) -> bool:
        return bool(self._user32.SetCursorPos(int(x), int(y)))

    def _send_mouse_input(self, flags: int, mouse_data: int = 0) -> bool:
        class MOUSEINPUT(ctypes.Structure):
            _fields_ = [
                ("dx", ctypes.c_long),
                ("dy", ctypes.c_long),
                ("mouseData", ctypes.c_uint32),
                ("dwFlags", ctypes.c_uint32),
                ("time", ctypes.c_uint32),
                ("dwExtraInfo", ctypes.c_size_t),
            ]

        class _INPUT_UNION(ctypes.Union):
            _fields_ = [("mi", MOUSEINPUT)]

        class INPUT(ctypes.Structure):
            _anonymous_ = ("u",)
            _fields_ = [("type", ctypes.c_uint32), ("u", _INPUT_UNION)]

        inp = INPUT(type=0, mi=MOUSEINPUT(0, 0, ctypes.c_uint32(mouse_data), flags, 0, 0))
        return self._user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT)) == 1

    def send_mouse_click(self, button: str, double: bool) -> bool:
        if button == "right":
            down, up = 0x0008, 0x0010
        elif button == "middle":
            down, up = 0x0020, 0x0040
        else:
            down, up = 0x0002, 0x0004
        ok = True
        for _ in range(2 if double else 1):
            ok = self._send_mouse_input(down) and self._send_mouse_input(up) and ok
        return ok

    def send_mouse_wheel(self, delta_y: int) -> bool:
        wheel = int(delta_y) * 120
        return self._send_mouse_input(0x0800, wheel)

    def switch_virtual_desktop(self, delta: int) -> bool:
        class KEYBDINPUT(ctypes.Structure):
            _fields_ = [
                ("wVk", ctypes.c_uint16),
                ("wScan", ctypes.c_uint16),
                ("dwFlags", ctypes.c_uint32),
                ("time", ctypes.c_uint32),
                ("dwExtraInfo", ctypes.c_size_t),
            ]

        class _INPUT_UNION(ctypes.Union):
            _fields_ = [("ki", KEYBDINPUT)]

        class INPUT(ctypes.Structure):
            _anonymous_ = ("u",)
            _fields_ = [("type", ctypes.c_uint32), ("u", _INPUT_UNION)]

        VK_CONTROL = 0x11
        VK_LWIN = 0x5B
        VK_LEFT = 0x25
        VK_RIGHT = 0x27
        KEYEVENTF_KEYUP = 0x0002
        arrow = VK_RIGHT if delta > 0 else VK_LEFT
        seq = [
            (VK_CONTROL, 0),
            (VK_LWIN, 0),
            (arrow, 0),
            (arrow, KEYEVENTF_KEYUP),
            (VK_LWIN, KEYEVENTF_KEYUP),
            (VK_CONTROL, KEYEVENTF_KEYUP),
        ]
        arr = (INPUT * len(seq))()
        for i, (vk, fl) in enumerate(seq):
            arr[i] = INPUT(type=1, ki=KEYBDINPUT(vk, 0, fl, 0, 0))
        return self._user32.SendInput(len(seq), ctypes.byref(arr), ctypes.sizeof(INPUT)) == len(seq)

    def find_window_by_title_prefix(self, prefix: str) -> int | None:
        for w in self.enum_windows():
            if w.title.startswith(prefix):
                return w.hwnd
        return None


def _parse_hwnd(window: WindowInfo) -> int | None:
    try:
        return int(window.address, 0)
    except ValueError:
        return None


class WindowsBackend(OSBackend):
    """Windows 10/11 OSBackend with taskbar-aware snapping, DWM bounds, and restore stack."""

    def __init__(self, dry_run: bool = False, api: Win32ApiProtocol | None = None) -> None:
        self.dry_run = dry_run
        self._custom_api = api is not None
        self._api: Win32ApiProtocol = api if api is not None else _CtypesWin32Api()
        self._work_areas: dict[int, tuple[int, int, int, int]] = {}
        self._minimized_stack: list[int] = []
        self._snap_state: dict[str, tuple[str, int, int, int, int, bool]] = {}

    def is_available(self) -> bool:
        return self._custom_api or sys.platform == "win32"

    def get_monitors(self) -> list[MonitorInfo]:
        raw = self._api.get_monitors()
        self._work_areas.clear()
        monitors: list[MonitorInfo] = []
        for idx, m in enumerate(raw):
            self._work_areas[m.id] = (m.work_x, m.work_y, m.work_width, m.work_height)
            monitors.append(
                MonitorInfo(
                    id=m.id,
                    name=m.name or f"Display-{idx}",
                    x=m.x,
                    y=m.y,
                    width=m.width,
                    height=m.height,
                    scale=1.0,
                    focused=m.focused or (idx == 0 and not any(x.focused for x in raw)),
                    active_workspace_id=1,
                )
            )
        return monitors

    def get_windows(self, active_workspace_only: bool = True) -> list[WindowInfo]:
        del active_workspace_only  # Virtual desktops already cloak inactive desktops via DWM
        raw = self._api.enum_windows()
        windows: list[WindowInfo] = []
        for z_idx, w in enumerate(raw):
            if not w.visible or w.iconic or w.cloaked:
                continue
            if w.ex_style & _WS_EX_TOOLWINDOW:
                continue
            if w.class_name in _SHELL_WINDOW_CLASSES:
                continue
            if not w.title.strip():
                continue
            if w.width <= 0 or w.height <= 0:
                continue
            windows.append(
                WindowInfo(
                    address=f"0x{w.hwnd:x}",
                    title=w.title,
                    app_class=w.class_name,
                    x=w.x,
                    y=w.y,
                    width=w.width,
                    height=w.height,
                    workspace_id=1,
                    focused=w.focused,
                    floating=True,
                    mapped=True,
                    monitor_id=w.monitor_id,
                    focus_history_id=z_idx,
                )
            )
        windows.sort(key=lambda w: (not w.focused, w.focus_history_id))
        return windows

    def get_cursor_position(self) -> tuple[float, float] | None:
        return self._api.get_cursor_pos()

    def focus_window(self, window: WindowInfo) -> bool:
        if self.dry_run:
            return True
        hwnd = _parse_hwnd(window)
        if hwnd is None:
            return False
        return self._api.focus_window(hwnd)

    def minimize_window(self, window: WindowInfo) -> bool:
        if self.dry_run:
            return True
        hwnd = _parse_hwnd(window)
        if hwnd is None:
            return False
        ok = self._api.show_window(hwnd, _SW_MINIMIZE)
        if ok:
            self._minimized_stack = [h for h in self._minimized_stack if h != hwnd]
            self._minimized_stack.append(hwnd)
        return ok

    def restore_minimized(self) -> bool:
        if self.dry_run:
            return True
        while self._minimized_stack:
            hwnd = self._minimized_stack.pop()
            if self._api.is_window(hwnd):
                self._api.show_window(hwnd, _SW_RESTORE)
                self._api.focus_window(hwnd)
                return True
        return False

    def close_window(self, window: WindowInfo) -> bool:
        if self.dry_run:
            return True
        self._snap_state.pop(window.address, None)
        hwnd = _parse_hwnd(window)
        if hwnd is None:
            return False
        return self._api.post_close(hwnd)

    def toggle_fullscreen(self, window: WindowInfo) -> bool:
        if self.dry_run:
            return True
        self._snap_state.pop(window.address, None)
        hwnd = _parse_hwnd(window)
        if hwnd is None:
            return False
        cmd = _SW_RESTORE if self._api.is_zoomed(hwnd) else _SW_MAXIMIZE
        return self._api.show_window(hwnd, cmd)

    def move_window(self, window: WindowInfo, x: int, y: int) -> bool:
        if self.dry_run:
            return True
        self._snap_state.pop(window.address, None)
        hwnd = _parse_hwnd(window)
        if hwnd is None:
            return False
        if self._api.is_zoomed(hwnd):
            self._api.show_window(hwnd, _SW_RESTORE)
        return self._api.set_window_pos(
            hwnd, 0, int(x), int(y), 0, 0, _SWP_NOSIZE | _SWP_NOZORDER | _SWP_NOACTIVATE
        )

    def _work_area_for(self, window: WindowInfo, monitor: MonitorInfo | None) -> tuple[int, int, int, int]:
        monitors = self.get_monitors()
        target_mon = monitor
        if target_mon is None:
            cx, cy = window.center
            for m in monitors:
                if m.x <= cx < m.x + m.logical_width and m.y <= cy < m.y + m.logical_height:
                    target_mon = m
                    break
            if target_mon is None:
                target_mon = self.get_primary_monitor()
        if target_mon.id in self._work_areas:
            return self._work_areas[target_mon.id]
        return (target_mon.x, target_mon.y, target_mon.logical_width, target_mon.logical_height)

    def snap_window_half(
        self,
        window: WindowInfo,
        side: str,
        monitor: MonitorInfo | None = None,
    ) -> bool:
        if self.dry_run:
            return True
        hwnd = _parse_hwnd(window)
        if hwnd is None:
            return False
        prev = self._snap_state.get(window.address)
        if prev is not None and prev[0] == side:
            _, orig_x, orig_y, orig_w, orig_h, was_zoomed = self._snap_state.pop(window.address)
            if was_zoomed:
                ok = self._api.show_window(hwnd, _SW_MAXIMIZE)
            else:
                ok = self._api.set_window_pos(hwnd, 0, orig_x, orig_y, orig_w, orig_h, _SWP_NOZORDER)
            if ok:
                self._api.focus_window(hwnd)
            return ok

        was_zoomed = self._api.is_zoomed(hwnd)
        next_state = (
            (side, prev[1], prev[2], prev[3], prev[4], prev[5])
            if prev is not None
            else (side, window.x, window.y, window.width, window.height, was_zoomed)
        )
        wx, wy, ww, wh = self._work_area_for(window, monitor)
        half_w = max(120, ww // 2)
        tx = wx if side == "left" else (wx + half_w)
        tw = half_w if side == "left" else max(120, ww - half_w)
        if was_zoomed:
            self._api.show_window(hwnd, _SW_RESTORE)
        ok = self._api.set_window_pos(hwnd, 0, tx, wy, tw, wh, _SWP_NOZORDER)
        if ok:
            self._snap_state[window.address] = next_state
            self._api.focus_window(hwnd)
        return ok

    def move_cursor(self, x: int, y: int) -> bool:
        if self.dry_run:
            return True
        return self._api.set_cursor_pos(int(x), int(y))

    def click(self, button: str = "left", double: bool = False) -> bool:
        if self.dry_run:
            return True
        return self._api.send_mouse_click(button, double=double)

    def scroll(self, delta_y: int) -> bool:
        if self.dry_run or delta_y == 0:
            return True
        return self._api.send_mouse_wheel(int(delta_y))

    def switch_workspace(self, delta: int) -> bool:
        if self.dry_run or delta == 0:
            return True
        return self._api.switch_virtual_desktop(int(delta))

    def ensure_fullscreen_by_title(self, title_prefix: str) -> bool:
        if self.dry_run:
            return True
        hwnd = self._api.find_window_by_title_prefix(title_prefix)
        if hwnd is None:
            return False
        return self._api.focus_window(hwnd)

    def set_window_topmost_by_title(self, title_prefix: str, topmost: bool) -> bool:
        hwnd = self._api.find_window_by_title_prefix(title_prefix)
        if hwnd is None:
            return False
        insert_after = _HWND_TOPMOST if topmost else _HWND_NOTOPMOST
        return self._api.set_window_pos(
            hwnd, insert_after, 0, 0, 0, 0, _SWP_NOMOVE | _SWP_NOSIZE | _SWP_NOACTIVATE
        )
