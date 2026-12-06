"""Cross-platform system tray controller (pystray + zero-dep Win32 Shell_NotifyIconW fallback)."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import sys
import threading
from typing import Any, Callable

from PIL import Image, ImageDraw


_STATUS_COLORS: dict[str, tuple[int, int, int, int]] = {
    "running": (52, 211, 153, 255),
    "paused": (251, 191, 36, 255),
    "dry_run": (56, 189, 248, 255),
    "stopped": (100, 116, 139, 255),
}


def create_tray_icon_image(status: str = "running", size: int = 64) -> Image.Image:
    """Render a crisp circular Vision eye/reticle icon in memory for the system tray."""
    accent = _STATUS_COLORS.get(status, _STATUS_COLORS["stopped"])
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    pad = max(2, size // 16)
    draw.ellipse((pad, pad, size - pad - 1, size - pad - 1), fill=(18, 22, 32, 255), outline=accent, width=max(2, size // 12))

    inner = size // 4
    draw.ellipse((inner, inner, size - inner, size - inner), outline=accent, width=max(1, size // 16))

    pupil = max(4, size // 5)
    c0 = (size - pupil) // 2
    draw.ellipse((c0, c0, c0 + pupil, c0 + pupil), fill=accent)
    return img


@dataclass
class TrayCallbacks:
    """Action hooks triggered from the system tray menu."""

    on_open_settings: Callable[[], None] | None = None
    on_toggle_hud: Callable[[], None] | None = None
    on_toggle_pause: Callable[[], None] | None = None
    on_toggle_run: Callable[[], None] | None = None
    on_restore_minimized: Callable[[], None] | None = None
    on_quit: Callable[[], None] | None = None


def _has_pystray() -> bool:
    try:
        import pystray  # noqa: F401
        return True
    except Exception:
        return False


def _safe_invoke(cb: Callable[[], None] | None) -> None:
    if cb is not None:
        try:
            cb()
        except Exception:
            pass


def _configure_win32_tray_dlls(user32: Any, kernel32: Any, shell32: Any) -> None:
    """Configure 64-bit-safe ctypes argtypes/restype for Win32 system tray APIs."""
    c_hwnd = ctypes.c_void_p
    c_uint = ctypes.c_uint32
    c_int = ctypes.c_int
    c_wparam = ctypes.c_size_t
    c_lparam = ctypes.c_ssize_t
    c_lresult = ctypes.c_ssize_t
    c_ptr = ctypes.c_void_p
    c_wstr = ctypes.c_wchar_p
    c_atom = ctypes.c_uint16

    kernel32.GetModuleHandleW.argtypes = [c_wstr]
    kernel32.GetModuleHandleW.restype = c_ptr

    user32.DefWindowProcW.argtypes = [c_hwnd, c_uint, c_wparam, c_lparam]
    user32.DefWindowProcW.restype = c_lresult

    user32.RegisterClassW.argtypes = [c_ptr]
    user32.RegisterClassW.restype = c_atom

    user32.CreateWindowExW.argtypes = [
        c_uint, c_wstr, c_wstr, c_uint, c_int, c_int, c_int, c_int, c_hwnd, c_ptr, c_ptr, c_ptr,
    ]
    user32.CreateWindowExW.restype = c_hwnd

    user32.DestroyWindow.argtypes = [c_hwnd]
    user32.DestroyWindow.restype = c_int

    user32.PostQuitMessage.argtypes = [c_int]
    user32.PostQuitMessage.restype = None

    user32.PostMessageW.argtypes = [c_hwnd, c_uint, c_wparam, c_lparam]
    user32.PostMessageW.restype = c_int

    user32.LoadIconW.argtypes = [c_ptr, c_ptr]
    user32.LoadIconW.restype = c_ptr

    user32.CreatePopupMenu.argtypes = []
    user32.CreatePopupMenu.restype = c_ptr

    user32.AppendMenuW.argtypes = [c_ptr, c_uint, c_wparam, c_wstr]
    user32.AppendMenuW.restype = c_int

    user32.GetCursorPos.argtypes = [c_ptr]
    user32.GetCursorPos.restype = c_int

    user32.SetForegroundWindow.argtypes = [c_hwnd]
    user32.SetForegroundWindow.restype = c_int

    user32.TrackPopupMenu.argtypes = [c_ptr, c_uint, c_int, c_int, c_int, c_hwnd, c_ptr]
    user32.TrackPopupMenu.restype = c_int

    user32.DestroyMenu.argtypes = [c_ptr]
    user32.DestroyMenu.restype = c_int

    user32.GetMessageW.argtypes = [c_ptr, c_hwnd, c_uint, c_uint]
    user32.GetMessageW.restype = c_int

    user32.TranslateMessage.argtypes = [c_ptr]
    user32.TranslateMessage.restype = c_int

    user32.DispatchMessageW.argtypes = [c_ptr]
    user32.DispatchMessageW.restype = c_lresult

    shell32.Shell_NotifyIconW.argtypes = [c_uint, c_ptr]
    shell32.Shell_NotifyIconW.restype = c_int


class TrayController:
    """Manages an optional system tray icon across Linux and Windows."""

    def __init__(self, callbacks: TrayCallbacks, tooltip: str = "Vision OS Control") -> None:
        self.callbacks = callbacks
        self._tooltip = tooltip
        self._status = "stopped"
        self._running = False
        self._pystray_icon = None
        self._thread: threading.Thread | None = None
        self._win32_hwnd: int = 0
        self._win32_wndproc_ref: Any = None
        self._win32_user32: Any = None

    @classmethod
    def is_supported(cls) -> bool:
        return _has_pystray() or sys.platform == "win32"

    @property
    def is_active(self) -> bool:
        return self._running

    def start(self) -> bool:
        if self._running:
            return True
        if _has_pystray():
            return self._start_pystray()
        if sys.platform == "win32":
            return self._start_win32_native()
        return False

    def _start_pystray(self) -> bool:
        import pystray

        menu = pystray.Menu(
            pystray.MenuItem("Open Settings / Control Center", lambda: _safe_invoke(self.callbacks.on_open_settings), default=True),
            pystray.MenuItem("Show / Hide HUD", lambda: _safe_invoke(self.callbacks.on_toggle_hud)),
            pystray.MenuItem("Start / Stop Tracking", lambda: _safe_invoke(self.callbacks.on_toggle_run)),
            pystray.MenuItem("Pause / Resume", lambda: _safe_invoke(self.callbacks.on_toggle_pause)),
            pystray.MenuItem("Restore Minimized Windows", lambda: _safe_invoke(self.callbacks.on_restore_minimized)),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Quit Vision", lambda: _safe_invoke(self.callbacks.on_quit)),
        )
        icon = pystray.Icon(
            "vision_os_control",
            create_tray_icon_image(self._status),
            title=self._tooltip,
            menu=menu,
        )
        self._pystray_icon = icon
        self._running = True
        self._thread = threading.Thread(target=icon.run, name="vision-tray", daemon=True)
        self._thread.start()
        return True

    def _start_win32_native(self) -> bool:
        """Zero-dependency Win32 Shell_NotifyIconW system tray implementation."""
        import ctypes
        from ctypes import wintypes

        WM_USER = 0x0400
        WM_TRAY = WM_USER + 20
        WM_DESTROY = 0x0002
        WM_COMMAND = 0x0111
        WM_CLOSE = 0x0010
        WM_LBUTTONDBLCLK = 0x0203
        WM_RBUTTONUP = 0x0205
        NIM_ADD = 0x00000000
        NIM_MODIFY = 0x00000001
        NIM_DELETE = 0x00000002
        NIF_MESSAGE = 0x00000001
        NIF_ICON = 0x00000002
        NIF_TIP = 0x00000004
        TPM_LEFTALIGN = 0x0000
        TPM_BOTTOMALIGN = 0x0020
        TPM_RIGHTBUTTON = 0x0002
        MF_STRING = 0x00000000
        MF_SEPARATOR = 0x00000800
        IDI_APPLICATION = 32512

        ID_OPEN = 1001
        ID_HUD = 1002
        ID_RUN = 1003
        ID_PAUSE = 1004
        ID_RESTORE = 1005
        ID_QUIT = 1006

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        shell32 = ctypes.WinDLL("shell32", use_last_error=True)
        _configure_win32_tray_dlls(user32, kernel32, shell32)
        self._win32_user32 = user32

        class NOTIFYICONDATAW(ctypes.Structure):
            _fields_ = [
                ("cbSize", wintypes.DWORD),
                ("hWnd", wintypes.HWND),
                ("uID", wintypes.UINT),
                ("uFlags", wintypes.UINT),
                ("uCallbackMessage", wintypes.UINT),
                ("hIcon", wintypes.HICON),
                ("szTip", wintypes.WCHAR * 128),
                ("dwState", wintypes.DWORD),
                ("dwStateMask", wintypes.DWORD),
                ("szInfo", wintypes.WCHAR * 256),
                ("uVersion", wintypes.UINT),
                ("szInfoTitle", wintypes.WCHAR * 64),
                ("dwInfoFlags", wintypes.DWORD),
            ]

        WNDPROC = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)

        class WNDCLASSW(ctypes.Structure):
            _fields_ = [
                ("style", wintypes.UINT),
                ("lpfnWndProc", WNDPROC),
                ("cbClsExtra", ctypes.c_int),
                ("cbWndExtra", ctypes.c_int),
                ("hInstance", wintypes.HINSTANCE),
                ("hIcon", wintypes.HICON),
                ("hCursor", wintypes.HANDLE),
                ("hbrBackground", wintypes.HBRUSH),
                ("lpszMenuName", wintypes.LPCWSTR),
                ("lpszClassName", wintypes.LPCWSTR),
            ]

        ready_ev = threading.Event()
        self._running = True

        def _tray_loop() -> None:
            def _wnd_proc(hwnd, msg, wparam, lparam):
                try:
                    if msg == WM_TRAY:
                        if lparam == WM_LBUTTONDBLCLK:
                            _safe_invoke(self.callbacks.on_open_settings)
                        elif lparam == WM_RBUTTONUP:
                            hmenu = user32.CreatePopupMenu()
                            user32.AppendMenuW(hmenu, MF_STRING, ID_OPEN, "Open Settings / Control Center")
                            user32.AppendMenuW(hmenu, MF_STRING, ID_HUD, "Show / Hide HUD")
                            user32.AppendMenuW(hmenu, MF_STRING, ID_RUN, "Start / Stop Tracking")
                            user32.AppendMenuW(hmenu, MF_STRING, ID_PAUSE, "Pause / Resume")
                            user32.AppendMenuW(hmenu, MF_STRING, ID_RESTORE, "Restore Minimized Windows")
                            user32.AppendMenuW(hmenu, MF_SEPARATOR, 0, None)
                            user32.AppendMenuW(hmenu, MF_STRING, ID_QUIT, "Quit Vision")
                            pt = wintypes.POINT()
                            user32.GetCursorPos(ctypes.byref(pt))
                            user32.SetForegroundWindow(hwnd)
                            user32.TrackPopupMenu(hmenu, TPM_LEFTALIGN | TPM_BOTTOMALIGN | TPM_RIGHTBUTTON, pt.x, pt.y, 0, hwnd, None)
                            user32.DestroyMenu(hmenu)
                        return 0
                    if msg == WM_COMMAND:
                        cmd_id = wparam & 0xFFFF
                        if cmd_id == ID_OPEN:
                            _safe_invoke(self.callbacks.on_open_settings)
                        elif cmd_id == ID_HUD:
                            _safe_invoke(self.callbacks.on_toggle_hud)
                        elif cmd_id == ID_RUN:
                            _safe_invoke(self.callbacks.on_toggle_run)
                        elif cmd_id == ID_PAUSE:
                            _safe_invoke(self.callbacks.on_toggle_pause)
                        elif cmd_id == ID_RESTORE:
                            _safe_invoke(self.callbacks.on_restore_minimized)
                        elif cmd_id == ID_QUIT:
                            _safe_invoke(self.callbacks.on_quit)
                        return 0
                    if msg == WM_CLOSE:
                        user32.DestroyWindow(hwnd)
                        return 0
                    if msg == WM_DESTROY:
                        nid_del = NOTIFYICONDATAW(cbSize=ctypes.sizeof(NOTIFYICONDATAW), hWnd=hwnd, uID=1)
                        shell32.Shell_NotifyIconW(NIM_DELETE, ctypes.byref(nid_del))
                        user32.PostQuitMessage(0)
                        return 0
                except Exception:
                    pass
                return user32.DefWindowProcW(hwnd, msg, wparam, lparam)

            hinst = kernel32.GetModuleHandleW(None)
            cls_name = f"VisionTrayWindowClass_{id(self)}"
            wnd_proc_ref = WNDPROC(_wnd_proc)
            self._win32_wndproc_ref = wnd_proc_ref
            wc = WNDCLASSW(
                lpfnWndProc=wnd_proc_ref,
                hInstance=hinst,
                lpszClassName=cls_name,
            )
            user32.RegisterClassW(ctypes.byref(wc))
            hwnd = user32.CreateWindowExW(0, cls_name, "VisionTrayHidden", 0, 0, 0, 0, 0, None, None, hinst, None)
            if not hwnd:
                self._win32_hwnd = 0
                self._running = False
                ready_ev.set()
                return
            self._win32_hwnd = int(hwnd)
            hicon = user32.LoadIconW(None, ctypes.c_void_p(IDI_APPLICATION))
            nid = NOTIFYICONDATAW(
                cbSize=ctypes.sizeof(NOTIFYICONDATAW),
                hWnd=hwnd,
                uID=1,
                uFlags=NIF_MESSAGE | NIF_ICON | NIF_TIP,
                uCallbackMessage=WM_TRAY,
                hIcon=hicon,
                szTip=self._tooltip[:127],
            )
            shell32.Shell_NotifyIconW(NIM_ADD, ctypes.byref(nid))
            ready_ev.set()

            msg = wintypes.MSG()
            while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                user32.TranslateMessage(ctypes.byref(msg))
                user32.DispatchMessageW(ctypes.byref(msg))
            self._win32_hwnd = 0
            self._running = False

        self._thread = threading.Thread(target=_tray_loop, name="vision-win32-tray", daemon=True)
        self._thread.start()
        ready_ev.wait(timeout=2.0)
        return self._win32_hwnd != 0

    def update_status(self, status: str, tooltip: str | None = None) -> None:
        self._status = status
        if tooltip is not None:
            self._tooltip = tooltip
        if not self._running:
            return
        if self._pystray_icon is not None:
            try:
                self._pystray_icon.icon = create_tray_icon_image(status)
                self._pystray_icon.title = self._tooltip
            except Exception:
                pass

    def stop(self) -> None:
        self._running = False
        if self._pystray_icon is not None:
            try:
                self._pystray_icon.stop()
            except Exception:
                pass
            self._pystray_icon = None
        if self._win32_hwnd and sys.platform == "win32":
            try:
                from ctypes import wintypes

                u32 = self._win32_user32
                if u32 is None:
                    u32 = ctypes.WinDLL("user32", use_last_error=True)
                    u32.PostMessageW.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_size_t, ctypes.c_ssize_t]
                    u32.PostMessageW.restype = ctypes.c_int
                u32.PostMessageW(wintypes.HWND(self._win32_hwnd), 0x0010, 0, 0)
            except Exception:
                pass
            self._win32_hwnd = 0
        self._win32_wndproc_ref = None
