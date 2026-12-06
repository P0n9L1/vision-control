"""Desktop Control Center GUI (tkinter) and live threaded runtime session."""

from __future__ import annotations

import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Callable

import cv2
import numpy as np
from PIL import Image, ImageTk

from vision.bindings import (
    GESTURE_DESCRIPTIONS,
    ActionId,
    GestureBindings,
    GestureId,
)
from vision.config import VisionConfig
from vision.controller import MouseYieldGuard, VisionController
from vision.filters import ScreenGazeFilter
from vision.os_backend import HyprlandBackend, create_os_backend, find_ydotool_socket
from vision.perception import (
    GazeCalibrator,
    GazeEstimator,
    GestureEngine,
    MediaPipeTracker,
    PersonalGazeEstimator,
    build_calibration_features,
    ensure_mediapipe_models,
    list_cameras,
    open_camera,
    resolve_camera_index,
)
from vision.settings import (
    VALID_PINCH_SENSITIVITIES,
    VALID_WINDOW_MODES,
    AppSettings,
)
from vision.tray import TrayCallbacks, TrayController
from vision.ui import HUD_WINDOW_TITLE, render_hud_frame
from vision.window_zones import OWN_WINDOW_PREFIXES, WindowZoneBinder, WindowZoneUpdate
from vision.zones import PersonalSessionCalibrator, ZoneGazeClassifier, ZoneGrid, ZoneUpdate, parse_grid_spec


CONTROL_CENTER_TITLE = "Vision Control Center"
_CAM_PREFIX_RE = re.compile(r"^(\d+)\s*:")


def parse_camera_choice(raw: str) -> str:
    """Normalize GUI camera label (e.g. '2: Webcam' -> '2', 'auto' -> 'auto')."""
    cleaned = (raw or "auto").strip()
    if not cleaned:
        return "auto"
    m = _CAM_PREFIX_RE.match(cleaned)
    if m:
        return m.group(1)
    return cleaned


class VisionRuntimeSession:
    """Thread-safe Look + Pinch control loop; produces HUD frames without calling GUI APIs off-thread."""

    def __init__(
        self,
        settings: AppSettings,
        bindings: GestureBindings,
        config: VisionConfig | None = None,
        mock: bool = False,
        has_tray: bool = False,
        on_status: Callable[[str], None] | None = None,
        on_stopped: Callable[[str | None], None] | None = None,
    ) -> None:
        self.cfg = config or VisionConfig()
        self.settings = settings
        self.settings.apply_to_config(self.cfg)
        self.bindings = bindings
        self.mock = mock
        self.has_tray = has_tray
        self.on_status = on_status
        self.on_stopped = on_stopped

        self._lock = threading.Lock()
        self._hud_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._hud_visible = self.cfg.show_preview
        self._latest_hud_bgr: np.ndarray | None = None
        self._paused_requested = bool(self.settings.start_paused)
        self._controller: VisionController | None = None
        self._backend = create_os_backend(dry_run=self.cfg.dry_run, force_mock=self.mock)
        self._running = False
        self._last_error: str | None = None
        self._backend_label = type(self._backend).__name__

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def backend_label(self) -> str:
        return self._backend_label

    @property
    def hud_visible(self) -> bool:
        return self._hud_visible

    def status_state(self) -> str:
        if not self._running:
            return "stopped"
        if self.cfg.dry_run:
            return "dry_run"
        if self._controller is not None and self._controller.paused:
            return "paused"
        return "running"

    def pop_latest_hud_bgr(self) -> np.ndarray | None:
        with self._hud_lock:
            frame = self._latest_hud_bgr
            self._latest_hud_bgr = None
            return frame

    def set_bindings(self, bindings: GestureBindings) -> None:
        with self._lock:
            self.bindings = bindings
            if self._controller is not None:
                self._controller.set_bindings(bindings)

    def apply_settings(self, settings: AppSettings) -> None:
        with self._lock:
            self.settings = settings
            self.settings.apply_to_config(self.cfg)
            self._hud_visible = self.settings.window_mode == "compact_hud"
            if isinstance(self._backend, HyprlandBackend):
                self._backend.dry_run = self.cfg.dry_run
            elif hasattr(self._backend, "dry_run"):
                setattr(self._backend, "dry_run", self.cfg.dry_run)

    def toggle_pause(self) -> bool:
        with self._lock:
            if self._controller is not None:
                res = self._controller.toggle_pause(time.monotonic())
            else:
                self._paused_requested = not self._paused_requested
                res = self._paused_requested
        self._notify_status()
        return res

    def toggle_dry_run(self) -> bool:
        with self._lock:
            self.cfg.dry_run = not self.cfg.dry_run
            self.settings.dry_run = self.cfg.dry_run
            if isinstance(self._backend, HyprlandBackend):
                self._backend.dry_run = self.cfg.dry_run
            elif hasattr(self._backend, "dry_run"):
                setattr(self._backend, "dry_run", self.cfg.dry_run)
            res = self.cfg.dry_run
        self._notify_status()
        return res

    def toggle_auto_focus(self) -> bool:
        with self._lock:
            self.cfg.auto_focus_on_gaze = not self.cfg.auto_focus_on_gaze
            self.settings.auto_focus_on_gaze = self.cfg.auto_focus_on_gaze
            return self.cfg.auto_focus_on_gaze

    def toggle_trace_cursor(self) -> bool:
        with self._lock:
            self.settings.trace_cursor = not self.settings.trace_cursor
            return self.settings.trace_cursor

    def set_hud_visible(self, visible: bool) -> None:
        with self._lock:
            self._hud_visible = bool(visible)
            hide = not self._hud_visible
        if hide:
            with self._hud_lock:
                self._latest_hud_bgr = None

    def toggle_hud_visible(self) -> bool:
        with self._lock:
            self._hud_visible = not self._hud_visible
            vis = self._hud_visible
        if not vis:
            with self._hud_lock:
                self._latest_hud_bgr = None
        return vis

    def restore_minimized(self) -> bool:
        return self._backend.restore_minimized()

    def set_hud_topmost(self, topmost: bool) -> bool:
        return self._backend.set_window_topmost_by_title(HUD_WINDOW_TITLE, topmost)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._last_error = None
        with self._hud_lock:
            self._latest_hud_bgr = None
        self._thread = threading.Thread(target=self._run_loop, name="vision-runtime", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> bool:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        with self._hud_lock:
            self._latest_hud_bgr = None
        alive = self.is_alive
        if not alive:
            self._running = False
            self._thread = None
        return not alive

    def _notify_status(self) -> None:
        if self.on_status is not None:
            try:
                self.on_status(self.status_state())
            except Exception:
                pass

    def _run_loop(self) -> None:
        self._running = True
        cap = None
        tracker = None
        try:
            face_p, hand_p = ensure_mediapipe_models(self.cfg.models_dir)
            backend = create_os_backend(dry_run=self.cfg.dry_run, force_mock=self.mock)
            self._backend = backend
            if isinstance(backend, HyprlandBackend) and backend._is_lua_ipc():
                self._backend_label = "Hyprland (Lua IPC)"
            else:
                self._backend_label = type(backend).__name__

            monitor = backend.get_primary_monitor()
            estimator = GazeEstimator(self.cfg.gazenet_onnx_path)
            personal_estimator = (
                PersonalGazeEstimator(self.cfg.personal_gazenet_onnx_path)
                if self.cfg.personal_gazenet_onnx_path.exists()
                else None
            )

            if self._stop_event.is_set():
                return

            cam_sel = parse_camera_choice(self.settings.camera)
            if cam_sel.isdigit():
                cam_idx = int(cam_sel)
                cap = open_camera(cam_idx, self.cfg.frame_width, self.cfg.frame_height, self.cfg.target_fps)
            elif sys.platform == "win32" and cam_sel.lower() == "auto":
                try:
                    cap = open_camera(0, self.cfg.frame_width, self.cfg.frame_height, self.cfg.target_fps)
                except RuntimeError:
                    cams = list_cameras()
                    cam_idx, _ = resolve_camera_index(cam_sel, cams)
                    cap = open_camera(cam_idx, self.cfg.frame_width, self.cfg.frame_height, self.cfg.target_fps)
            else:
                cams = list_cameras()
                cam_idx, _ = resolve_camera_index(cam_sel, cams)
                cap = open_camera(cam_idx, self.cfg.frame_width, self.cfg.frame_height, self.cfg.target_fps)
            if self._stop_event.is_set():
                return

            tracker = MediaPipeTracker(face_p, hand_p)
            if self._stop_event.is_set():
                return

            calibrator: GazeCalibrator | None = None
            session_calibrator: PersonalSessionCalibrator | None = None
            use_session_cal = self.settings.use_session_calibration

            if personal_estimator is not None:
                if self.cfg.personal_session_calibration_path.exists():
                    loaded_s = PersonalSessionCalibrator.load(self.cfg.personal_session_calibration_path)
                    if (
                        loaded_s.screen_width == monitor.logical_width
                        and loaded_s.screen_height == monitor.logical_height
                    ):
                        session_calibrator = loaded_s
            else:
                if self.cfg.calibration_path.exists():
                    loaded = GazeCalibrator.load(self.cfg.calibration_path)
                    if loaded.version == 3 and loaded.feature_mode == estimator.feature_mode and loaded.feature_dim == 10:
                        calibrator = loaded
                if calibrator is None:
                    self._last_error = (
                        "No valid calibration profile found. Click 'Run Calibration' on Setup & Tools first."
                    )
                    return

            cols, rows = parse_grid_spec(self.settings.grid)
            cur_mode = self.settings.mode
            gaze_filter = ScreenGazeFilter(
                screen_width=monitor.logical_width,
                screen_height=monitor.logical_height,
                min_cutoff=self.cfg.gaze_min_cutoff,
                beta=self.cfg.gaze_beta,
                d_cutoff=self.cfg.gaze_d_cutoff,
                deadzone_px=self.cfg.gaze_deadzone_px,
            )
            zone_grid = ZoneGrid(monitor.logical_width, monitor.logical_height, cols=cols, rows=rows)
            active_cal = session_calibrator if (use_session_cal and session_calibrator is not None) else None
            zone_classifier = ZoneGazeClassifier(
                grid=zone_grid,
                sigma_x_norm=active_cal.sigma_x_norm if active_cal is not None else None,
                sigma_y_norm=active_cal.sigma_y_norm if active_cal is not None else None,
                switch_dwell_ms=self.cfg.zone_switch_dwell_ms,
            )
            window_binder = WindowZoneBinder(
                grid=zone_grid,
                monitor_x=monitor.x,
                monitor_y=monitor.y,
                switch_dwell_ms=self.cfg.zone_switch_dwell_ms,
            )
            gesture_engine = GestureEngine(
                config=self.cfg,
                onnx_path=self.cfg.gesturenet_onnx_path,
                bindings=self.bindings,
            )
            controller = VisionController(
                backend=backend,
                config=self.cfg,
                gesture_engine=gesture_engine,
                bindings=self.bindings,
            )
            if self._paused_requested:
                controller.toggle_pause(time.monotonic())
            self._controller = controller
            self._notify_status()

            def _filter_monitor_windows():
                all_w = backend.get_windows()
                if self.settings.exclude_app_window_from_gaze:
                    ext = [w for w in all_w if not w.title.startswith(OWN_WINDOW_PREFIXES)]
                else:
                    ext = [
                        w
                        for w in all_w
                        if not w.title.startswith(("Vision OS Control", "Vision Calibration", "Vision Gaze Sandbox"))
                    ]
                mx0, my0 = monitor.x, monitor.y
                mx1, my1 = mx0 + monitor.logical_width, my0 + monitor.logical_height
                return [
                    w
                    for w in ext
                    if w.monitor_id == monitor.id or (mx0 <= w.center[0] < mx1 and my0 <= w.center[1] < my1)
                ]

            last_win_poll = 0.0
            windows = _filter_monitor_windows()
            last_gaze_xy: tuple[float, float] | None = None
            last_zone_update: ZoneUpdate | None = None
            last_win_zone: WindowZoneUpdate | None = None
            prev_t = time.monotonic()
            fps = 30.0
            prev_paused = controller.paused
            mouse_guard = MouseYieldGuard()

            while not self._stop_event.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    time.sleep(0.01)
                    continue
                if self.cfg.mirror_camera:
                    frame = cv2.flip(frame, 1)

                now = time.monotonic()
                dt = max(now - prev_t, 1e-4)
                fps = 0.9 * fps + 0.1 * (1.0 / dt)
                prev_t = now

                if now - last_win_poll >= 1.0 / self.cfg.window_poll_hz:
                    windows = _filter_monitor_windows()
                    last_win_poll = now

                face, hand = tracker.process(frame, now)

                if face is not None and not face.is_blinking:
                    pred = estimator.predict(face)
                    if personal_estimator is not None:
                        raw_x, raw_y = personal_estimator.predict_screen_xy(
                            face, pred, monitor.logical_width, monitor.logical_height
                        )
                        if session_calibrator is not None and use_session_cal:
                            raw_x, raw_y = session_calibrator.predict_px(
                                raw_x, raw_y, monitor.logical_width, monitor.logical_height
                            )
                    else:
                        assert calibrator is not None
                        feat = build_calibration_features(face, pred)
                        raw_x, raw_y = calibrator.predict(feat)

                    if cur_mode == "zones":
                        last_zone_update = zone_classifier.update(raw_x, raw_y, now)
                        last_gaze_xy = (last_zone_update.zone.cx + monitor.x, last_zone_update.zone.cy + monitor.y)
                    else:
                        fx, fy = gaze_filter(raw_x, raw_y, now)
                        last_gaze_xy = (fx + monitor.x, fy + monitor.y)

                snap_override = None
                if cur_mode == "zones" and last_zone_update is not None:
                    last_win_zone = window_binder.update(
                        last_zone_update.probabilities,
                        last_zone_update.calibrated_x + monitor.x,
                        last_zone_update.calibrated_y + monitor.y,
                        windows,
                        now,
                    )
                    snap_override = last_win_zone.to_snap_result()
                    if last_win_zone.window is not None:
                        win = last_win_zone.window
                        pad_x = min(8.0, max(0.0, win.width * 0.25))
                        pad_y = min(8.0, max(0.0, win.height * 0.25))
                        last_gaze_xy = (
                            min(max(last_zone_update.zone.cx + monitor.x, float(win.x + pad_x)), float(win.right - pad_x)),
                            min(max(last_zone_update.zone.cy + monitor.y, float(win.y + pad_y)), float(win.bottom - pad_y)),
                        )
                else:
                    last_win_zone = None

                with self._lock:
                    state = controller.step(last_gaze_xy, hand, windows, now, snap_override=snap_override)
                    trace_cursor = self.settings.trace_cursor
                    show_hud = self._hud_visible

                if state.paused != prev_paused:
                    prev_paused = state.paused
                    self._notify_status()

                if trace_cursor and not state.paused and last_gaze_xy is not None:
                    target_xy = (int(last_gaze_xy[0]), int(last_gaze_xy[1]))
                    if mouse_guard.should_move_cursor(backend.get_cursor_position(), target_xy, now):
                        backend.move_cursor(*target_xy)
                else:
                    mouse_guard.reset()

                if show_hud and not self._stop_event.is_set():
                    gaze_mode = (
                        personal_estimator.feature_mode if personal_estimator is not None else estimator.feature_mode
                    )
                    hud_mode_label = (
                        f"{gaze_mode} | zones {cols}x{rows} (win-bind)"
                        if cur_mode == "zones"
                        else f"{gaze_mode} | cursor"
                    )
                    hud = render_hud_frame(
                        bgr_frame=frame,
                        face=face,
                        hand=hand,
                        state=state,
                        windows=windows,
                        monitor=monitor,
                        feature_mode=hud_mode_label,
                        dry_run=self.cfg.dry_run,
                        fps=fps,
                        trace_cursor=trace_cursor,
                        window_zone_update=last_win_zone if cur_mode == "zones" else None,
                        zone_grid=zone_grid if cur_mode == "zones" else None,
                    )
                    with self._hud_lock:
                        self._latest_hud_bgr = hud
        except Exception as exc:  # noqa: BLE001
            self._last_error = str(exc)
        finally:
            self._running = False
            with self._hud_lock:
                self._latest_hud_bgr = None
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            if tracker is not None:
                try:
                    tracker.close()
                except Exception:
                    pass
            self._notify_status()
            if self.on_stopped is not None:
                try:
                    self.on_stopped(self._last_error)
                except Exception:
                    pass


class VisionDesktopApp:
    """User-friendly desktop Control Center for gesture bindings, behavior settings, and tray control."""

    def __init__(self, start_running: bool = False, start_in_tray: bool = False) -> None:
        self.cfg = VisionConfig()
        self.settings = AppSettings.load_or_default(self.cfg.settings_path)
        self.settings.apply_to_config(self.cfg)
        self.bindings = GestureBindings.load_or_default(self.cfg.gesture_bindings_path)
        self._default_backend_name = type(create_os_backend(dry_run=True)).__name__

        self.root = tk.Tk()
        self.root.title(CONTROL_CENTER_TITLE)
        self.root.geometry("880x680")
        self.root.minsize(740, 560)
        self._apply_theme()

        self._ui_queue: queue.Queue[Callable[[], None]] = queue.Queue()
        self._quitting = False
        self._hud_window: tk.Toplevel | None = None
        self._hud_label: tk.Label | None = None
        self._hud_photo: ImageTk.PhotoImage | None = None
        self._hud_topmost_state: bool | None = None
        self._hud_topmost_retries: int = 0

        self.tray = TrayController(
            callbacks=TrayCallbacks(
                on_open_settings=lambda: self._enqueue(self.show_window),
                on_toggle_hud=lambda: self._enqueue(self._toggle_hud),
                on_toggle_pause=lambda: self._enqueue(self._toggle_pause),
                on_toggle_run=lambda: self._enqueue(self._toggle_run),
                on_restore_minimized=lambda: self._enqueue(self._restore_minimized),
                on_quit=lambda: self._enqueue(self.quit_app),
            ),
            tooltip="Vision OS Control",
        )
        self._tray_active = self.tray.start()
        self.session: VisionRuntimeSession | None = None

        self._build_ui()
        self._sync_ui_from_data()
        self._refresh_status_bar()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close_request)
        self.root.bind("<Unmap>", self._on_unmap)
        self.root.bind("<KeyPress-Pause>", lambda _e: self._toggle_pause())
        self.root.bind("<KeyPress-p>", self._on_root_pause_key)
        self.root.after(80, self._drain_ui_queue)
        self.root.after(33, self._poll_hud_frame)

        if start_running:
            self.root.after(150, self._start_session)
        if (start_in_tray or self.settings.window_mode == "tray_only") and self._tray_active:
            self.root.after(200, self.hide_to_tray)

    def _apply_theme(self) -> None:
        bg = "#131722"
        fg = "#e5e9f0"
        panel = "#1b2130"
        btn_bg = "#243045"
        btn_hover = "#334463"
        accent = "#38bdf8"

        self.root.configure(bg=bg)
        # Ensure Combobox dropdown Listbox popup is dark with light readable text on all platforms
        self.root.option_add("*TCombobox*Listbox.background", panel)
        self.root.option_add("*TCombobox*Listbox.foreground", fg)
        self.root.option_add("*TCombobox*Listbox.selectBackground", "#2b3b57")
        self.root.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")

        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(".", background=bg, foreground=fg, fieldbackground=panel)
        style.configure("TFrame", background=bg)
        style.configure("TLabelframe", background=bg, foreground=accent)
        style.configure("TLabelframe.Label", background=bg, foreground=accent, font=("TkDefaultFont", 10, "bold"))
        style.configure("TLabel", background=bg, foreground=fg)
        style.configure("TCheckbutton", background=bg, foreground=fg)
        style.map(
            "TCheckbutton",
            background=[("active", bg)],
            foreground=[("active", fg)],
            indicatorbackground=[("selected", accent), ("!selected", panel)],
            indicatorforeground=[("selected", "#0b0f19")],
        )
        style.configure("TNotebook", background=bg, borderwidth=0)
        style.configure("TNotebook.Tab", background=panel, foreground=fg, padding=(12, 6))
        style.map("TNotebook.Tab", background=[("selected", "#263147")], foreground=[("selected", "#7dd3fc")])
        style.configure("TButton", background=btn_bg, foreground=fg, padding=(10, 5))
        style.map("TButton", background=[("active", btn_hover)], foreground=[("active", "#ffffff")])
        style.configure(
            "TEntry",
            fieldbackground=panel,
            foreground=fg,
            insertcolor=fg,
            bordercolor="#2d3952",
        )
        style.map(
            "TEntry",
            fieldbackground=[("focus", "#222a3d"), ("!focus", panel)],
            foreground=[("focus", "#ffffff"), ("!focus", fg)],
        )
        style.configure(
            "TCombobox",
            fieldbackground=panel,
            background=btn_bg,
            foreground=fg,
            selectbackground=panel,
            selectforeground=fg,
            arrowcolor=fg,
            bordercolor="#2d3952",
        )
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", panel), ("focus", panel), ("active", panel), ("disabled", "#151924")],
            background=[("readonly", btn_bg), ("active", btn_hover), ("pressed", btn_hover)],
            foreground=[("readonly", fg), ("focus", fg), ("active", fg), ("disabled", "#64748b")],
            selectbackground=[("readonly", panel), ("focus", panel)],
            selectforeground=[("readonly", fg), ("focus", fg)],
            arrowcolor=[("readonly", fg), ("active", "#ffffff"), ("disabled", "#64748b")],
        )

    def _enqueue(self, fn: Callable[[], None]) -> None:
        self._ui_queue.put(fn)

    def _drain_ui_queue(self) -> None:
        while True:
            try:
                fn = self._ui_queue.get_nowait()
            except queue.Empty:
                break
            try:
                fn()
            except Exception:
                pass
        if not self._quitting:
            self.root.after(80, self._drain_ui_queue)

    def _destroy_hud_window(self) -> None:
        if self._hud_window is not None:
            try:
                self._hud_window.destroy()
            except tk.TclError:
                pass
            self._hud_window = None
            self._hud_label = None
            self._hud_photo = None
            self._hud_topmost_state = None
            self._hud_topmost_retries = 0

    def _sync_hud_topmost(self) -> None:
        if self._hud_window is None:
            return
        want_top = bool(self.settings.hud_always_on_top)
        if self._hud_topmost_state == want_top:
            return
        try:
            self._hud_window.attributes("-topmost", want_top)
        except tk.TclError:
            pass
        applied = True
        is_hypr = self.session is not None and isinstance(self.session._backend, HyprlandBackend)
        if is_hypr:
            try:
                applied = self.session.set_hud_topmost(want_top)
            except Exception:
                applied = False
        if not applied and is_hypr and self._hud_topmost_retries < 45:
            self._hud_topmost_retries += 1
            self._hud_topmost_state = None
        else:
            self._hud_topmost_state = want_top
            self._hud_topmost_retries = 0

    def _ensure_hud_window(self) -> None:
        if self._hud_window is None:
            win = tk.Toplevel(self.root)
            win.title(HUD_WINDOW_TITLE)
            win.configure(bg="#0d1117")
            win.protocol("WM_DELETE_WINDOW", self._on_hud_close_request)
            win.bind("<KeyPress-q>", lambda _e: self._stop_session())
            win.bind("<KeyPress-Escape>", lambda _e: self._stop_session())
            win.bind("<KeyPress-h>", lambda _e: self._hide_hud_from_hotkey())
            win.bind("<KeyPress-p>", lambda _e: self._toggle_pause())
            win.bind("<KeyPress-d>", lambda _e: self._toggle_dry_run())
            win.bind("<KeyPress-t>", lambda _e: self._toggle_trace_cursor())
            win.bind("<KeyPress-f>", lambda _e: self._toggle_auto_focus())

            lbl = tk.Label(win, bg="#0d1117", borderwidth=0)
            lbl.pack(fill="both", expand=True)
            self._hud_window = win
            self._hud_label = lbl
            self._hud_topmost_state = None
            self._hud_topmost_retries = 0

        self._sync_hud_topmost()

    def _poll_hud_frame(self) -> None:
        if self._quitting:
            return
        try:
            sess = self.session
            if sess is None or not sess.is_alive or not sess.hud_visible:
                if self._hud_window is not None:
                    self._destroy_hud_window()
            else:
                if self._hud_window is not None:
                    self._sync_hud_topmost()
                bgr = sess.pop_latest_hud_bgr()
                if bgr is not None:
                    self._ensure_hud_window()
                    if self._hud_label is not None:
                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        pil_img = Image.fromarray(rgb)
                        photo = ImageTk.PhotoImage(image=pil_img)
                        self._hud_label.configure(image=photo)
                        self._hud_photo = photo
        except Exception:
            pass
        finally:
            if not self._quitting:
                self.root.after(33, self._poll_hud_frame)

    def _on_hud_close_request(self) -> None:
        if self.settings.close_to_tray and self.session is not None and self.session.is_alive:
            self.session.set_hud_visible(False)
            self._destroy_hud_window()
        else:
            self._stop_session()

    def _hide_hud_from_hotkey(self) -> None:
        if self.session is not None:
            self.session.set_hud_visible(False)
        self._destroy_hud_window()

    def _toggle_dry_run(self) -> None:
        if self.session is not None and self.session.is_alive:
            val = self.session.toggle_dry_run()
            self.var_dry_run.set(val)

    def _toggle_auto_focus(self) -> None:
        if self.session is not None and self.session.is_alive:
            val = self.session.toggle_auto_focus()
            self.var_auto_focus.set(val)

    def _toggle_trace_cursor(self) -> None:
        if self.session is not None and self.session.is_alive:
            val = self.session.toggle_trace_cursor()
            self.var_trace_cursor.set(val)

    def _build_ui(self) -> None:
        top = ttk.Frame(self.root, padding=10)
        top.pack(fill="x")

        self.status_var = tk.StringVar(value="Status: Stopped")
        self.status_lbl = ttk.Label(top, textvariable=self.status_var, font=("TkDefaultFont", 11, "bold"))
        self.status_lbl.pack(side="left")

        btns = ttk.Frame(top)
        btns.pack(side="right")
        self.run_btn = ttk.Button(btns, text="Start", command=self._toggle_run)
        self.run_btn.pack(side="left", padx=3)
        self.pause_btn = ttk.Button(btns, text="Pause", command=self._toggle_pause)
        self.pause_btn.pack(side="left", padx=3)
        ttk.Button(btns, text="Show/Hide HUD", command=self._toggle_hud).pack(side="left", padx=3)
        if self._tray_active:
            ttk.Button(btns, text="Hide to Tray", command=self.hide_to_tray).pack(side="left", padx=3)
        ttk.Button(btns, text="Quit", command=self.quit_app).pack(side="left", padx=3)

        nb = ttk.Notebook(self.root)
        nb.pack(fill="both", expand=True, padx=10, pady=(0, 10))

        self.tab_bindings = ttk.Frame(nb, padding=12)
        self.tab_behavior = ttk.Frame(nb, padding=12)
        self.tab_tools = ttk.Frame(nb, padding=12)
        nb.add(self.tab_bindings, text="Gesture Bindings")
        nb.add(self.tab_behavior, text="Behavior & Window")
        nb.add(self.tab_tools, text="Setup & Tools")

        self._build_bindings_tab()
        self._build_behavior_tab()
        self._build_tools_tab()

    def _build_bindings_tab(self) -> None:
        info = ttk.Label(
            self.tab_bindings,
            text="Uncheck 'Enabled' on any gesture to disable it completely (Action = none).",
        )
        info.pack(anchor="w", pady=(0, 8))

        grid_frame = ttk.Frame(self.tab_bindings)
        grid_frame.pack(fill="both", expand=True)

        ttk.Label(grid_frame, text="Enabled", font=("TkDefaultFont", 9, "bold")).grid(row=0, column=0, padx=6, pady=4, sticky="w")
        ttk.Label(grid_frame, text="Gesture", font=("TkDefaultFont", 9, "bold")).grid(row=0, column=1, padx=6, pady=4, sticky="w")
        ttk.Label(grid_frame, text="Action", font=("TkDefaultFont", 9, "bold")).grid(row=0, column=2, padx=6, pady=4, sticky="w")
        ttk.Label(grid_frame, text="Description", font=("TkDefaultFont", 9, "bold")).grid(row=0, column=3, padx=6, pady=4, sticky="w")

        self._binding_vars: dict[GestureId, tuple[tk.BooleanVar, tk.StringVar]] = {}
        action_values = [a.value for a in ActionId if a != ActionId.NONE]

        for row_idx, gid in enumerate(GestureId, start=1):
            en_var = tk.BooleanVar(value=True)
            act_var = tk.StringVar(value=ActionId.FOCUS_OR_CLICK.value)
            chk = ttk.Checkbutton(
                grid_frame,
                variable=en_var,
                command=lambda g=gid: self._on_binding_toggle(g),
            )
            chk.grid(row=row_idx, column=0, padx=6, pady=5, sticky="w")
            ttk.Label(grid_frame, text=gid.value).grid(row=row_idx, column=1, padx=6, pady=5, sticky="w")
            cb = ttk.Combobox(grid_frame, textvariable=act_var, values=action_values, state="readonly", width=22)
            cb.grid(row=row_idx, column=2, padx=6, pady=5, sticky="w")
            cb.bind("<<ComboboxSelected>>", lambda _e, g=gid: self._on_binding_combo(g))
            ttk.Label(grid_frame, text=GESTURE_DESCRIPTIONS[gid]).grid(row=row_idx, column=3, padx=6, pady=5, sticky="w")
            self._binding_vars[gid] = (en_var, act_var)

        bar = ttk.Frame(self.tab_bindings)
        bar.pack(fill="x", pady=(12, 0))
        ttk.Button(bar, text="Save & Apply", command=self._save_bindings).pack(side="left", padx=4)
        ttk.Button(bar, text="Disable All", command=self._disable_all_bindings).pack(side="left", padx=4)
        ttk.Button(bar, text="Windows Defaults", command=lambda: self._apply_binding_preset("windows")).pack(side="left", padx=4)
        ttk.Button(bar, text="Hyprland Preset", command=lambda: self._apply_binding_preset("hyprland")).pack(side="left", padx=4)

    def _build_behavior_tab(self) -> None:
        win_box = ttk.LabelFrame(self.tab_behavior, text="Window & System Tray Behavior", padding=10)
        win_box.pack(fill="x", pady=(0, 10))

        self.var_window_mode = tk.StringVar()
        self.var_close_to_tray = tk.BooleanVar()
        self.var_minimize_to_tray = tk.BooleanVar()
        self.var_hud_topmost = tk.BooleanVar()
        self.var_exclude_own = tk.BooleanVar()

        ttk.Label(win_box, text="Window Mode:").grid(row=0, column=0, sticky="w", padx=6, pady=4)
        ttk.Combobox(win_box, textvariable=self.var_window_mode, values=list(VALID_WINDOW_MODES), state="readonly", width=18).grid(row=0, column=1, sticky="w", padx=6, pady=4)
        ttk.Checkbutton(win_box, text="Close HUD / app hides instead of stopping", variable=self.var_close_to_tray).grid(row=1, column=0, columnspan=2, sticky="w", padx=6, pady=3)
        ttk.Checkbutton(win_box, text="Minimize hides Control Center to tray", variable=self.var_minimize_to_tray).grid(row=2, column=0, columnspan=2, sticky="w", padx=6, pady=3)
        ttk.Checkbutton(win_box, text="Keep HUD window always on top", variable=self.var_hud_topmost).grid(row=1, column=2, columnspan=2, sticky="w", padx=12, pady=3)
        ttk.Checkbutton(win_box, text="Exclude Vision Control Center from gaze snapping", variable=self.var_exclude_own).grid(row=2, column=2, columnspan=2, sticky="w", padx=12, pady=3)

        gaze_box = ttk.LabelFrame(self.tab_behavior, text="Gaze, Camera & Control", padding=10)
        gaze_box.pack(fill="x", pady=(0, 10))

        self.var_camera = tk.StringVar()
        self.var_mode = tk.StringVar()
        self.var_grid = tk.StringVar()
        self.var_dry_run = tk.BooleanVar()
        self.var_auto_focus = tk.BooleanVar()
        self.var_trace_cursor = tk.BooleanVar()
        self.var_mirror = tk.BooleanVar()
        self.var_start_paused = tk.BooleanVar()

        if sys.platform == "win32":
            self._camera_choices = ["auto", "0", "1"]
        else:
            self._camera_choices = ["auto"] + [f"{i}: {name}" for i, name in list_cameras()]
        ttk.Label(gaze_box, text="Camera:").grid(row=0, column=0, sticky="w", padx=6, pady=4)
        self.cam_combo = ttk.Combobox(gaze_box, textvariable=self.var_camera, values=self._camera_choices, width=20)
        self.cam_combo.grid(row=0, column=1, sticky="w", padx=6, pady=4)
        if sys.platform == "win32":
            threading.Thread(target=self._probe_cameras_async, name="vision-cam-probe", daemon=True).start()
        ttk.Label(gaze_box, text="Target Mode:").grid(row=0, column=2, sticky="w", padx=12, pady=4)
        ttk.Combobox(gaze_box, textvariable=self.var_mode, values=["zones", "cursor"], state="readonly", width=12).grid(row=0, column=3, sticky="w", padx=6, pady=4)
        ttk.Label(gaze_box, text="Zone Grid:").grid(row=0, column=4, sticky="w", padx=12, pady=4)
        ttk.Combobox(gaze_box, textvariable=self.var_grid, values=["3x2", "3x3", "4x3", "6x4", "10x5"], state="readonly", width=10).grid(row=0, column=5, sticky="w", padx=6, pady=4)

        ttk.Checkbutton(gaze_box, text="Dry-Run (no OS actions)", variable=self.var_dry_run).grid(row=1, column=0, columnspan=2, sticky="w", padx=6, pady=3)
        ttk.Checkbutton(gaze_box, text="Auto-focus window on gaze", variable=self.var_auto_focus).grid(row=1, column=2, columnspan=2, sticky="w", padx=12, pady=3)
        ttk.Checkbutton(gaze_box, text="Move OS cursor with gaze", variable=self.var_trace_cursor).grid(row=1, column=4, columnspan=2, sticky="w", padx=12, pady=3)
        ttk.Checkbutton(gaze_box, text="Mirror webcam", variable=self.var_mirror).grid(row=2, column=0, columnspan=2, sticky="w", padx=6, pady=3)
        ttk.Checkbutton(gaze_box, text="Start paused", variable=self.var_start_paused).grid(row=2, column=2, columnspan=2, sticky="w", padx=12, pady=3)

        pinch_box = ttk.LabelFrame(self.tab_behavior, text="Pinch & Gesture Tuning", padding=10)
        pinch_box.pack(fill="x", pady=(0, 10))

        self.var_pinch_sens = tk.StringVar()
        self.var_drag_gain = tk.StringVar()
        self.var_scroll_sens = tk.StringVar()
        self.var_scroll_inertia = tk.StringVar()
        self.var_close_ms = tk.StringVar()
        self.var_pause_ms = tk.StringVar()

        ttk.Label(pinch_box, text="Pinch Sensitivity:").grid(row=0, column=0, sticky="w", padx=6, pady=4)
        ttk.Combobox(pinch_box, textvariable=self.var_pinch_sens, values=list(VALID_PINCH_SENSITIVITIES), state="readonly", width=14).grid(row=0, column=1, sticky="w", padx=6, pady=4)
        ttk.Label(pinch_box, text="Drag Gain:").grid(row=0, column=2, sticky="w", padx=12, pady=4)
        ttk.Entry(pinch_box, textvariable=self.var_drag_gain, width=10).grid(row=0, column=3, sticky="w", padx=6, pady=4)
        ttk.Label(pinch_box, text="Scroll Sens:").grid(row=0, column=4, sticky="w", padx=12, pady=4)
        ttk.Entry(pinch_box, textvariable=self.var_scroll_sens, width=10).grid(row=0, column=5, sticky="w", padx=6, pady=4)

        ttk.Label(pinch_box, text="Close Fist Hold (ms):").grid(row=1, column=0, sticky="w", padx=6, pady=4)
        ttk.Entry(pinch_box, textvariable=self.var_close_ms, width=14).grid(row=1, column=1, sticky="w", padx=6, pady=4)
        ttk.Label(pinch_box, text="Pause Peace Hold (ms):").grid(row=1, column=2, sticky="w", padx=12, pady=4)
        ttk.Entry(pinch_box, textvariable=self.var_pause_ms, width=10).grid(row=1, column=3, sticky="w", padx=6, pady=4)
        ttk.Label(pinch_box, text="Scroll Inertia (0-0.95):").grid(row=1, column=4, sticky="w", padx=12, pady=4)
        ttk.Entry(pinch_box, textvariable=self.var_scroll_inertia, width=10).grid(row=1, column=5, sticky="w", padx=6, pady=4)

        ttk.Button(self.tab_behavior, text="Save & Apply Settings", command=self._save_settings).pack(anchor="w", pady=(4, 0))

    def _build_tools_tab(self) -> None:
        self.tools_info_var = tk.StringVar()
        ttk.Label(self.tab_tools, textvariable=self.tools_info_var, justify="left").pack(anchor="w", pady=(0, 12))

        row1 = ttk.Frame(self.tab_tools)
        row1.pack(fill="x", pady=4)
        ttk.Button(row1, text="Download MediaPipe Models", command=lambda: self._run_cli_tool(["setup-models"])).pack(side="left", padx=4)
        ttk.Button(row1, text="Run Calibration", command=lambda: self._run_cli_tool(["calibrate"])).pack(side="left", padx=4)
        ttk.Button(row1, text="Open Gaze Sandbox", command=lambda: self._run_cli_tool(["test-gaze", "--window-bind"])).pack(side="left", padx=4)

        row2 = ttk.Frame(self.tab_tools)
        row2.pack(fill="x", pady=8)
        ttk.Button(row2, text="Restore Minimized Windows", command=self._restore_minimized).pack(side="left", padx=4)
        ttk.Button(row2, text="Reset Settings & Bindings to Default", command=self._reset_all).pack(side="left", padx=4)

    def _probe_cameras_async(self) -> None:
        try:
            cams = list_cameras()
        except Exception:
            return
        choices = ["auto"] + [f"{i}: {name}" for i, name in cams]

        def _apply() -> None:
            self._camera_choices = choices
            if hasattr(self, "cam_combo"):
                self.cam_combo.configure(values=choices)

        self._enqueue(_apply)

    def _sync_ui_from_data(self) -> None:
        for gid, (en_var, act_var) in self._binding_vars.items():
            aid = self.bindings.get_action(gid)
            if aid == ActionId.NONE:
                en_var.set(False)
            else:
                en_var.set(True)
                act_var.set(aid.value)

        s = self.settings
        self.var_window_mode.set(s.window_mode)
        self.var_close_to_tray.set(s.close_to_tray)
        self.var_minimize_to_tray.set(s.minimize_to_tray)
        self.var_hud_topmost.set(s.hud_always_on_top)
        self.var_exclude_own.set(s.exclude_app_window_from_gaze)

        cam_display = s.camera
        for choice in self._camera_choices:
            if parse_camera_choice(choice) == s.camera:
                cam_display = choice
                break
        self.var_camera.set(cam_display)

        self.var_mode.set(s.mode)
        self.var_grid.set(s.grid)
        self.var_dry_run.set(s.dry_run)
        self.var_auto_focus.set(s.auto_focus_on_gaze)
        self.var_trace_cursor.set(s.trace_cursor)
        self.var_mirror.set(s.mirror_camera)
        self.var_start_paused.set(s.start_paused)
        self.var_pinch_sens.set(s.pinch_sensitivity)
        self.var_drag_gain.set(f"{s.drag_gain_x:.2f}")
        self.var_scroll_sens.set(f"{s.scroll_sensitivity:.1f}")
        self.var_scroll_inertia.set(f"{s.scroll_inertia:.2f}")
        self.var_close_ms.set(f"{s.close_hold_ms:.0f}")
        self.var_pause_ms.set(f"{s.pause_hold_ms:.0f}")

        lines = [
            f"Platform: {sys.platform} | OS Backend: {self._default_backend_name}",
            f"Tray Support: {'Active' if self._tray_active else 'Unavailable (install pystray on Linux)'}",
        ]
        if sys.platform.startswith("linux"):
            ydo_sock = find_ydotool_socket()
            if shutil.which("ydotool") and ydo_sock is not None:
                lines.append(f"ydotool daemon (scroll/click): OK ({ydo_sock})")
            elif shutil.which("ydotool"):
                lines.append("ydotool daemon (scroll/click): INACTIVE — run 'systemctl --user enable --now ydotool'")
            else:
                lines.append("ydotool daemon (scroll/click): MISSING — install ydotool for scroll/clicks")
        lines.extend(
            [
                f"PersonalGazeNet ONNX: {'READY' if self.cfg.personal_gazenet_onnx_path.exists() else 'NOT FOUND'}",
                f"GazeNet ONNX: {'READY' if self.cfg.gazenet_onnx_path.exists() else 'NOT FOUND'}",
                f"GestureNet ONNX: {'READY' if self.cfg.gesturenet_onnx_path.exists() else 'NOT FOUND'}",
                f"Settings File: {self.cfg.settings_path}",
                f"Bindings File: {self.cfg.gesture_bindings_path}",
            ]
        )
        self.tools_info_var.set("\n".join(lines))

    def _on_binding_toggle(self, gid: GestureId) -> None:
        en_var, act_var = self._binding_vars[gid]
        if en_var.get() and act_var.get() == ActionId.NONE.value:
            act_var.set(ActionId.FOCUS_OR_CLICK.value)

    def _on_binding_combo(self, gid: GestureId) -> None:
        en_var, _ = self._binding_vars[gid]
        en_var.set(True)

    def _collect_bindings_from_ui(self) -> GestureBindings:
        gb = GestureBindings()
        for gid, (en_var, act_var) in self._binding_vars.items():
            if not en_var.get():
                gb.disable(gid)
            else:
                gb.set_binding(gid, act_var.get())
        return gb

    def _save_bindings(self) -> None:
        self.bindings = self._collect_bindings_from_ui()
        self.bindings.save(self.cfg.gesture_bindings_path)
        if self.session is not None:
            self.session.set_bindings(self.bindings)
        self._refresh_status_bar()

    def _disable_all_bindings(self) -> None:
        self.bindings.disable_all()
        self.bindings.save(self.cfg.gesture_bindings_path)
        self._sync_ui_from_data()
        if self.session is not None:
            self.session.set_bindings(self.bindings)

    def _apply_binding_preset(self, preset: str) -> None:
        self.bindings.apply_preset(preset)
        self.bindings.save(self.cfg.gesture_bindings_path)
        self._sync_ui_from_data()
        if self.session is not None:
            self.session.set_bindings(self.bindings)

    def _save_settings(self) -> None:
        try:
            drag_gain = float(self.var_drag_gain.get())
            cand = AppSettings(
                camera=parse_camera_choice(self.var_camera.get()),
                mode=self.var_mode.get(),
                grid=self.var_grid.get().strip() or "6x4",
                mirror_camera=bool(self.var_mirror.get()),
                use_session_calibration=self.settings.use_session_calibration,
                auto_focus_on_gaze=bool(self.var_auto_focus.get()),
                trace_cursor=bool(self.var_trace_cursor.get()),
                dry_run=bool(self.var_dry_run.get()),
                start_paused=bool(self.var_start_paused.get()),
                pinch_sensitivity=self.var_pinch_sens.get(),
                drag_gain_x=drag_gain,
                drag_gain_y=drag_gain,
                scroll_sensitivity=float(self.var_scroll_sens.get()),
                scroll_inertia=float(self.var_scroll_inertia.get()),
                close_hold_ms=float(self.var_close_ms.get()),
                pause_hold_ms=float(self.var_pause_ms.get()),
                window_mode=self.var_window_mode.get(),
                hud_always_on_top=bool(self.var_hud_topmost.get()),
                close_to_tray=bool(self.var_close_to_tray.get()),
                minimize_to_tray=bool(self.var_minimize_to_tray.get()),
                exclude_app_window_from_gaze=bool(self.var_exclude_own.get()),
            )
            cand.validate()
        except ValueError as exc:
            messagebox.showerror("Invalid Settings", str(exc))
            return

        self.settings = cand
        self.settings.apply_to_config(self.cfg)
        self.settings.save(self.cfg.settings_path)
        if self.session is not None:
            self.session.apply_settings(self.settings)
        self._hud_topmost_retries = 0
        self._sync_hud_topmost()
        self._refresh_status_bar()

    def _start_session(self) -> None:
        if self.session is not None and self.session.is_alive:
            if not self.session.stop(timeout=5.0):
                messagebox.showerror("Vision Busy", "Previous camera session is still shutting down. Wait a moment.")
                return
        self._save_bindings()
        self.session = VisionRuntimeSession(
            settings=self.settings,
            bindings=self.bindings,
            config=self.cfg,
            has_tray=self._tray_active or True,
            on_status=lambda _st: self._enqueue(self._refresh_status_bar),
            on_stopped=lambda err: self._enqueue(lambda: self._on_session_stopped(err)),
        )
        self.session.start()
        self._refresh_status_bar()

    def _stop_session(self) -> None:
        self._destroy_hud_window()
        if self.session is not None:
            self.session.stop(timeout=5.0)
        self._refresh_status_bar()

    def _on_session_stopped(self, err: str | None) -> None:
        self._destroy_hud_window()
        self._refresh_status_bar()
        if err:
            messagebox.showerror("Vision Runtime Error", err)

    def _toggle_run(self) -> None:
        if self.session is not None and self.session.is_alive:
            self._stop_session()
        else:
            self._start_session()

    def _toggle_pause(self) -> None:
        if self.session is not None and self.session.is_alive:
            self.session.toggle_pause()
            self._refresh_status_bar()

    def _on_root_pause_key(self, event) -> None:
        w = getattr(event, "widget", None)
        if w is not None:
            cls = w.winfo_class()
            if cls in ("Entry", "TEntry", "Text"):
                return
            if cls == "TCombobox":
                try:
                    if str(w.cget("state")) != "readonly":
                        return
                except tk.TclError:
                    return
        self._toggle_pause()

    def _toggle_hud(self) -> None:
        if self.session is not None and self.session.is_alive:
            vis = self.session.toggle_hud_visible()
            if not vis:
                self._destroy_hud_window()

    def _restore_minimized(self) -> None:
        if self.session is not None:
            self.session.restore_minimized()
        else:
            create_os_backend(dry_run=False).restore_minimized()

    def _run_cli_tool(self, args: list[str]) -> None:
        # Release webcam before launching external Calibration / Sandbox tool
        self._stop_session()
        subprocess.Popen([sys.executable, "-m", "vision.cli", *args])

    def _reset_all(self) -> None:
        self.settings = AppSettings()
        self.settings.apply_to_config(self.cfg)
        self.settings.save(self.cfg.settings_path)
        self.bindings.reset_defaults()
        self.bindings.save(self.cfg.gesture_bindings_path)
        self._sync_ui_from_data()
        if self.session is not None:
            self.session.set_bindings(self.bindings)
            self.session.apply_settings(self.settings)

    def _refresh_status_bar(self) -> None:
        st = self.session.status_state() if (self.session is not None and self.session.is_alive) else "stopped"
        backend_txt = self.session.backend_label if self.session is not None else self._default_backend_name
        self.status_var.set(f"Status: {st.upper()} | Backend: {backend_txt}")
        self.run_btn.configure(text="Stop" if st != "stopped" else "Start")
        self.pause_btn.configure(text="Resume" if st == "paused" else "Pause")
        if self._tray_active:
            self.tray.update_status(st, f"Vision OS Control ({st})")

    def show_window(self) -> None:
        self.root.deiconify()
        self.root.lift()
        self.root.focus_force()

    def hide_to_tray(self) -> None:
        if self._tray_active:
            self.root.withdraw()

    def _on_unmap(self, _event) -> None:
        try:
            if self._tray_active and self.settings.minimize_to_tray and self.root.state() == "iconic":
                self.root.withdraw()
        except tk.TclError:
            pass

    def _on_close_request(self) -> None:
        if self._tray_active and self.settings.close_to_tray:
            self.hide_to_tray()
            return
        self.quit_app()

    def quit_app(self) -> None:
        self._quitting = True
        self._stop_session()
        self.tray.stop()
        try:
            self.root.destroy()
        except tk.TclError:
            pass

    def run(self) -> None:
        self.root.mainloop()


def launch_desktop_app(start_running: bool = False, start_in_tray: bool = False) -> None:
    """Launch the tkinter Desktop Control Center & optional system tray icon."""
    app_win = VisionDesktopApp(start_running=start_running, start_in_tray=start_in_tray)
    app_win.run()
