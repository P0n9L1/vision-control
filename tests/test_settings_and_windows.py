"""Tests for AppSettings, GestureBindings presets/disabling, WindowsBackend, tray icons, and CLI config commands."""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pytest
from typer.testing import CliRunner

from vision.app_gui import VisionRuntimeSession, parse_camera_choice
from vision.bindings import ActionId, GestureBindings, GestureId
from vision.cli import app
from vision.config import VisionConfig
from vision.os_backend.base import WindowInfo
from vision.os_backend.windows import RawWin32Monitor, RawWin32Window, WindowsBackend
from vision.settings import PINCH_SENSITIVITY_PRESETS, AppSettings
from vision.tray import TrayCallbacks, TrayController, create_tray_icon_image
from vision.window_zones import filter_external_windows


class _FakeWin32Api:
    """In-memory Win32 mock for verifying WindowsBackend cleanly on any platform."""

    def __init__(self) -> None:
        self.monitors = [
            RawWin32Monitor(
                id=1,
                name=r"\\.\DISPLAY1",
                x=0,
                y=0,
                width=1920,
                height=1080,
                work_x=0,
                work_y=0,
                work_width=1920,
                work_height=1032,  # 48px Windows 11 taskbar at bottom
                focused=True,
            ),
            RawWin32Monitor(
                id=2,
                name=r"\\.\DISPLAY2",
                x=1920,
                y=0,
                width=1920,
                height=1080,
                work_x=1920,
                work_y=0,
                work_width=1920,
                work_height=1080,
                focused=False,
            ),
        ]
        self.windows = [
            RawWin32Window(hwnd=101, title="Focused App", class_name="Chrome_WidgetWin_1", x=100, y=50, width=900, height=700, focused=True, monitor_id=1),
            RawWin32Window(hwnd=102, title="Explorer", class_name="CabinetWClass", x=900, y=80, width=800, height=700, focused=False, monitor_id=1),
            RawWin32Window(hwnd=103, title="Taskbar Shell", class_name="Shell_TrayWnd", x=0, y=1032, width=1920, height=48, focused=False, monitor_id=1),
            RawWin32Window(hwnd=104, title="Cloaked UWP", class_name="ApplicationFrameWindow", x=0, y=0, width=500, height=500, cloaked=True, monitor_id=1),
            RawWin32Window(hwnd=105, title="Floating Tooltip", class_name="tooltips_class32", x=10, y=10, width=100, height=40, ex_style=0x00000080, monitor_id=1),
            RawWin32Window(hwnd=106, title="Already Minimized", class_name="Notepad", x=50, y=50, width=400, height=300, iconic=True, monitor_id=1),
        ]
        self.zoomed: set[int] = set()
        self.calls: list[str] = []
        self.cursor = (500.0, 400.0)

    def get_monitors(self):
        return list(self.monitors)

    def enum_windows(self):
        return list(self.windows)

    def get_cursor_pos(self):
        return self.cursor

    def is_window(self, hwnd: int) -> bool:
        return any(w.hwnd == hwnd for w in self.windows)

    def is_zoomed(self, hwnd: int) -> bool:
        return hwnd in self.zoomed

    def focus_window(self, hwnd: int) -> bool:
        self.calls.append(f"focus:{hwnd}")
        return True

    def show_window(self, hwnd: int, cmd: int) -> bool:
        self.calls.append(f"show:{hwnd}:{cmd}")
        if cmd == 3:
            self.zoomed.add(hwnd)
        elif cmd == 9:
            self.zoomed.discard(hwnd)
        return True

    def set_window_pos(self, hwnd: int, insert_after: int, x: int, y: int, w: int, h: int, flags: int) -> bool:
        self.calls.append(f"pos:{hwnd}:{insert_after}:{x},{y},{w},{h}:{flags}")
        return True

    def post_close(self, hwnd: int) -> bool:
        self.calls.append(f"close:{hwnd}")
        return True

    def set_cursor_pos(self, x: int, y: int) -> bool:
        self.cursor = (float(x), float(y))
        self.calls.append(f"cursor:{x},{y}")
        return True

    def send_mouse_click(self, button: str, double: bool) -> bool:
        self.calls.append(f"click:{button}:dbl={double}")
        return True

    def send_mouse_wheel(self, delta_y: int) -> bool:
        self.calls.append(f"wheel:{delta_y}")
        return True

    def switch_virtual_desktop(self, delta: int) -> bool:
        self.calls.append(f"vdesktop:{delta}")
        return True

    def find_window_by_title_prefix(self, prefix: str) -> int | None:
        for w in self.windows:
            if w.title.startswith(prefix):
                return w.hwnd
        return None


def test_app_settings_validation_presets_and_roundtrip(tmp_path: Path) -> None:
    s = AppSettings(
        window_mode="tray_only",
        pinch_sensitivity="strict",
        scroll_inertia=0.45,
        close_to_tray=True,
        minimize_to_tray=False,
        hud_always_on_top=True,
        grid="4x3",
    )
    cfg = VisionConfig()
    s.apply_to_config(cfg)
    assert cfg.show_preview is False
    assert cfg.hud_always_on_top is True
    assert cfg.scroll_inertia == pytest.approx(0.45)
    assert cfg.pinch_ratio_enter == pytest.approx(PINCH_SENSITIVITY_PRESETS["strict"]["pinch_ratio_enter"])
    assert cfg.pinch_drag_exit_ratio == pytest.approx(PINCH_SENSITIVITY_PRESETS["strict"]["pinch_drag_exit_ratio"])
    assert cfg.pinch_release_grace_ms == pytest.approx(PINCH_SENSITIVITY_PRESETS["strict"]["pinch_release_grace_ms"])
    assert cfg.pinch_enter_hold_ms == pytest.approx(PINCH_SENSITIVITY_PRESETS["strict"]["pinch_enter_hold_ms"])
    assert cfg.pinch_max_gap_cm == pytest.approx(PINCH_SENSITIVITY_PRESETS["strict"]["pinch_max_gap_cm"])

    out = tmp_path / "vision_settings.json"
    s.save(out)
    loaded = AppSettings.load(out)
    assert loaded == s

    with pytest.raises(ValueError, match="window_mode"):
        AppSettings(window_mode="invalid_mode").validate()
    with pytest.raises(ValueError, match="pinch_sensitivity"):
        AppSettings(pinch_sensitivity="ultra").validate()
    with pytest.raises(ValueError, match="scroll_inertia"):
        AppSettings(scroll_inertia=-0.1).validate()
    with pytest.raises(ValueError, match="scroll_inertia"):
        AppSettings(scroll_inertia=1.0).validate()


def test_gesture_bindings_disable_and_presets() -> None:
    gb = GestureBindings()
    assert gb.is_enabled(GestureId.FIST_HOLD) is True
    gb.disable(GestureId.FIST_HOLD)
    assert gb.is_enabled(GestureId.FIST_HOLD) is False
    assert gb.get_action(GestureId.FIST_HOLD) == ActionId.NONE

    gb.apply_preset("hyprland")
    assert gb.get_action(GestureId.PALM_SWIPE_LEFT) == ActionId.WORKSPACE_PREV
    assert gb.get_action(GestureId.PALM_SWIPE_RIGHT) == ActionId.WORKSPACE_NEXT

    gb.disable_all()
    assert all(not gb.is_enabled(g) for g in GestureId)


def test_windows_backend_filtering_snapping_and_restore_stack() -> None:
    api = _FakeWin32Api()
    backend = WindowsBackend(dry_run=False, api=api)
    assert backend.is_available() is True

    mons = backend.get_monitors()
    assert len(mons) == 2 and mons[0].focused is True

    wins = backend.get_windows()
    titles = [w.title for w in wins]
    assert titles == ["Focused App", "Explorer"]

    explorer = wins[1]
    assert backend.snap_window_half(explorer, "left") is True
    # Respects 1032px work_height (excludes 48px taskbar)
    assert "pos:102:0:0,0,960,1032:" in "|".join(api.calls)
    assert "focus:102" in api.calls

    # Toggling same side restores original (900, 80, 800, 700) bounds
    api.calls.clear()
    assert backend.snap_window_half(explorer, "left") is True
    assert "pos:102:0:900,80,800,700:" in "|".join(api.calls)
    assert "focus:102" in api.calls

    # Maximize -> move_window restores from zoomed first
    assert backend.toggle_maximize(explorer) is True
    assert 102 in api.zoomed
    assert backend.move_window(explorer, 250, 120) is True
    assert 102 not in api.zoomed

    # Minimize + LIFO restore_minimized
    assert backend.minimize_window(explorer) is True
    assert backend.restore_minimized() is True
    assert api.calls[-2:] == ["show:102:9", "focus:102"]

    assert backend.click("left", double=True) is True
    assert backend.scroll(-3) is True
    assert backend.switch_workspace(1) is True
    assert backend.set_window_topmost_by_title("Focused App", True) is True


def test_tray_icon_and_controller_and_window_filtering() -> None:
    for status in ("running", "paused", "dry_run", "stopped"):
        img = create_tray_icon_image(status=status, size=32)
        assert img.size == (32, 32)
        assert img.mode == "RGBA"

    tray = TrayController(callbacks=TrayCallbacks())
    tray.update_status("paused", "Vision Paused")
    assert tray._status == "paused"

    wins = [
        WindowInfo("0x1", "Vision Control Center", "Tk", 0, 0, 800, 600, 1),
        WindowInfo("0x2", "Vision Mini", "Tk", 0, 0, 200, 100, 1),
        WindowInfo("0x3", "Visual Studio Code", "Code", 100, 100, 900, 700, 1),
    ]
    ext = filter_external_windows(wins)
    assert [w.title for w in ext] == ["Visual Studio Code"]


def test_cli_settings_and_bindings_disable(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        "vision.cli.VisionConfig",
        lambda: VisionConfig(calibration_path=tmp_path / "calibration_profile.json"),
    )
    runner = CliRunner()

    res_s = runner.invoke(
        app,
        ["settings", "--window-mode", "tray_only", "--pinch-sensitivity", "strict", "--always-on-top", "--scroll-inertia", "0.35"],
    )
    assert res_s.exit_code == 0
    saved_s = AppSettings.load(tmp_path / "vision_settings.json")
    assert saved_s.window_mode == "tray_only"
    assert saved_s.pinch_sensitivity == "strict"
    assert saved_s.hud_always_on_top is True
    assert saved_s.scroll_inertia == pytest.approx(0.35)

    res_b = runner.invoke(
        app,
        ["bindings", "--preset", "hyprland", "--disable", "fist_hold"],
    )
    assert res_b.exit_code == 0
    assert "DISABLED" in res_b.stdout
    saved_b = GestureBindings.load(tmp_path / "gesture_bindings.json")
    assert saved_b.get_action(GestureId.FIST_HOLD) == ActionId.NONE
    assert saved_b.get_action(GestureId.PALM_SWIPE_RIGHT) == ActionId.WORKSPACE_NEXT


def test_parse_camera_choice_and_repeated_session_restart(tmp_path: Path, monkeypatch) -> None:
    assert parse_camera_choice("auto") == "auto"
    assert parse_camera_choice("2: HD Webcam") == "2"
    assert parse_camera_choice("0") == "0"
    assert parse_camera_choice("  ") == "auto"

    cap_events: list[str] = []
    tracker_events: list[str] = []

    class _FakeCap:
        def read(self):
            return True, np.zeros((240, 320, 3), dtype=np.uint8)

        def release(self):
            cap_events.append("released")

    class _FakeTracker:
        def __init__(self, *_args, **_kwargs):
            tracker_events.append("opened")

        def process(self, _frame, _now):
            return None, None

        def close(self):
            tracker_events.append("closed")

    class _FakePersonalEst:
        feature_mode = "personal_v3"

        def __init__(self, *_args, **_kwargs):
            pass

    monkeypatch.setattr("vision.app_gui.ensure_mediapipe_models", lambda _d: (tmp_path / "f.task", tmp_path / "h.task"))
    monkeypatch.setattr("vision.app_gui.list_cameras", lambda: [(0, "Mock Cam")])
    monkeypatch.setattr("vision.app_gui.open_camera", lambda *_a, **_k: _FakeCap())
    monkeypatch.setattr("vision.app_gui.MediaPipeTracker", _FakeTracker)
    monkeypatch.setattr("vision.app_gui.GazeEstimator", lambda *_a, **_k: object())
    monkeypatch.setattr("vision.app_gui.PersonalGazeEstimator", _FakePersonalEst)

    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True)
    (models_dir / "personal_gazenet.onnx").write_bytes(b"dummy")

    cfg = VisionConfig(models_dir=models_dir, calibration_path=tmp_path / "calibration_profile.json")
    sess = VisionRuntimeSession(
        settings=AppSettings(window_mode="compact_hud"),
        bindings=GestureBindings(),
        config=cfg,
        mock=True,
    )

    for cycle in range(2):
        sess.start()
        deadline = time.monotonic() + 2.0
        hud = None
        while time.monotonic() < deadline:
            hud = sess.pop_latest_hud_bgr()
            if hud is not None:
                break
            time.sleep(0.01)
        assert hud is not None, f"HUD frame not produced in cycle {cycle}"
        assert sess.stop(timeout=2.0) is True
        assert sess.is_alive is False

    assert cap_events == ["released", "released"]
    assert tracker_events == ["opened", "closed", "opened", "closed"]


def test_win32_ctypes_dll_signatures_configure_64bit_types():
    import ctypes
    from vision.os_backend.windows import _configure_win32_api_dlls
    from vision.tray import _configure_win32_tray_dlls

    class _FakeFn:
        argtypes = None
        restype = None

    class _FakeDll:
        def __init__(self, names: tuple[str, ...]) -> None:
            for n in names:
                setattr(self, n, _FakeFn())

    tray_user32 = _FakeDll(
        (
            "DefWindowProcW",
            "RegisterClassW",
            "CreateWindowExW",
            "DestroyWindow",
            "PostQuitMessage",
            "PostMessageW",
            "LoadIconW",
            "CreatePopupMenu",
            "AppendMenuW",
            "GetCursorPos",
            "SetForegroundWindow",
            "TrackPopupMenu",
            "DestroyMenu",
            "GetMessageW",
            "TranslateMessage",
            "DispatchMessageW",
        )
    )
    tray_kernel32 = _FakeDll(("GetModuleHandleW",))
    tray_shell32 = _FakeDll(("Shell_NotifyIconW",))
    _configure_win32_tray_dlls(tray_user32, tray_kernel32, tray_shell32)

    assert tray_user32.DefWindowProcW.argtypes == [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_size_t, ctypes.c_ssize_t]
    assert tray_user32.DefWindowProcW.restype is ctypes.c_ssize_t
    assert tray_user32.CreateWindowExW.restype is ctypes.c_void_p
    assert tray_user32.PostMessageW.argtypes == [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_size_t, ctypes.c_ssize_t]
    assert tray_kernel32.GetModuleHandleW.restype is ctypes.c_void_p
    assert tray_shell32.Shell_NotifyIconW.argtypes == [ctypes.c_uint32, ctypes.c_void_p]

    api_user32 = _FakeDll(
        (
            "SetProcessDpiAwarenessContext",
            "SetProcessDPIAware",
            "EnumDisplayMonitors",
            "GetMonitorInfoW",
            "GetWindowRect",
            "GetForegroundWindow",
            "EnumWindows",
            "IsWindowVisible",
            "IsIconic",
            "GetWindowLongW",
            "InternalGetWindowText",
            "GetClassNameW",
            "MonitorFromWindow",
            "GetCursorPos",
            "IsWindow",
            "IsZoomed",
            "BringWindowToTop",
            "SetForegroundWindow",
            "GetWindowThreadProcessId",
            "AttachThreadInput",
            "ShowWindow",
            "SetWindowPos",
            "PostMessageW",
            "SetCursorPos",
            "SendInput",
        )
    )
    api_kernel32 = _FakeDll(("GetCurrentThreadId",))
    api_dwmapi = _FakeDll(("DwmGetWindowAttribute",))
    _configure_win32_api_dlls(api_user32, api_kernel32, api_dwmapi)

    assert api_user32.InternalGetWindowText.argtypes == [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_int]
    assert api_user32.GetForegroundWindow.restype is ctypes.c_void_p
    assert api_user32.MonitorFromWindow.restype is ctypes.c_void_p
    assert api_user32.SetWindowPos.argtypes[:2] == [ctypes.c_void_p, ctypes.c_void_p]
    assert api_user32.SendInput.argtypes == [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_int]
    assert api_dwmapi.DwmGetWindowAttribute.argtypes == [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32]


def test_session_pop_latest_hud_does_not_contend_on_controller_lock():
    sess = VisionRuntimeSession(
        settings=AppSettings(window_mode="compact_hud"),
        bindings=GestureBindings(),
        mock=True,
    )
    sample = np.zeros((16, 16, 3), dtype=np.uint8)
    with sess._lock:
        with sess._hud_lock:
            sess._latest_hud_bgr = sample
        # Holding controller lock must NOT block UI thread popping HUD frames
        popped = sess.pop_latest_hud_bgr()
    assert popped is sample
    assert sess.pop_latest_hud_bgr() is None

