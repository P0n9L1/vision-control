"""Command-line interface for Vision OS Control."""

from __future__ import annotations

import math
import os
import shutil
import sys
import time
from pathlib import Path

# Set Qt/Wayland and MediaPipe log env vars BEFORE importing cv2/mediapipe
if os.environ.get("XDG_SESSION_TYPE") == "wayland":
    os.environ.setdefault("QT_QPA_PLATFORM", "xcb")
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from vision.bindings import (
    ACTION_DESCRIPTIONS,
    GESTURE_DESCRIPTIONS,
    ActionId,
    GestureBindings,
    GestureId,
)
from vision.config import VisionConfig
from vision.controller import MouseYieldGuard, VisionController
from vision.filters import ScreenGazeFilter
from vision.os_backend import HyprlandBackend, WindowsBackend, create_os_backend, find_ydotool_socket
from vision.perception import (
    GazeCalibrator,
    GazeEstimator,
    GestureEngine,
    MediaPipeTracker,
    PersonalGazeEstimator,
    build_calibration_features,
    collect_personal_gaze_dataset,
    collect_personal_gestures_dataset,
    ensure_mediapipe_models,
    list_cameras,
    list_v4l2_cameras,
    open_camera,
    resolve_camera_index,
)
from vision.settings import (
    VALID_PINCH_SENSITIVITIES,
    VALID_WINDOW_MODES,
    AppSettings,
)
from vision.tray import TrayCallbacks, TrayController
from vision.perception.contribute import (
    CONSENT_VERSION,
    VALID_CAMERA_MOUNTS,
    VALID_GLASSES,
    VALID_LIGHTING,
    ContributorMetadata,
    build_consent_text,
    generate_subject_id,
    package_contribution_bundle,
    utc_now_iso,
    validate_contribution_bundle,
)
from vision.ui import (
    HUD_WINDOW_TITLE,
    render_hud_frame,
    run_fullscreen_gaze_test,
    run_interactive_calibration,
    run_personal_session_calibration,
)
from vision.window_zones import (
    WindowZoneBinder,
    WindowZoneUpdate,
    filter_external_windows,
)
from vision.zones import (
    PersonalSessionCalibrator,
    ZoneGazeClassifier,
    ZoneGrid,
    ZoneUpdate,
    next_grid_preset,
    parse_grid_spec,
)

app = typer.Typer(
    name="vision",
    help="Apple Vision Pro-style Look + Pinch OS control via webcam and compact neural networks.",
    no_args_is_help=True,
)
console = Console()


def _resolve_and_open_camera(camera: str, cfg: VisionConfig) -> tuple[cv2.VideoCapture, int, str]:
    try:
        cam_idx, cam_name = resolve_camera_index(camera)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    cfg.camera_index = cam_idx
    try:
        cap = open_camera(cam_idx, cfg.frame_width, cfg.frame_height, cfg.target_fps)
    except RuntimeError as exc:
        raise typer.BadParameter(str(exc)) from exc
    return cap, cam_idx, cam_name


@app.command("doctor")
def doctor(
    camera: str = typer.Option(
        "auto",
        help="Camera index (e.g. '0') or name substring (e.g. 'Logitech').",
    ),
) -> None:
    """Inspect OS window backend, webcam, ONNX Runtime providers, and model files."""
    cfg = VisionConfig()
    table = Table(title="Vision Environment Diagnostics")
    table.add_column("Check", style="cyan")
    table.add_column("Status", style="green")
    table.add_column("Details")

    # OS Backend
    if sys.platform == "win32":
        win_backend = WindowsBackend()
        mons = win_backend.get_monitors()
        wins = win_backend.get_windows()
        table.add_row(
            "Windows Win32 API",
            "OK",
            f"{len(mons)} monitor(s), {len(wins)} active window(s)",
        )
    else:
        hypr = HyprlandBackend()
        if hypr.is_available():
            mons = hypr.get_monitors()
            wins = hypr.get_windows()
            mode_tag = "Lua IPC" if hypr._is_lua_ipc() else "legacy IPC"
            table.add_row(
                f"Hyprland IPC ({mode_tag})",
                "OK",
                f"{len(mons)} monitor(s), {len(wins)} active window(s)",
            )
        else:
            table.add_row("Hyprland IPC", "UNAVAILABLE", "Will fall back to MockOSBackend")

        # ydotool daemon (needed for Wayland clicks & scrolling; Hyprland window ops don't need it)
        ydo_sock = find_ydotool_socket()
        if shutil.which("ydotool") and ydo_sock is not None:
            table.add_row("ydotool daemon", "OK", f"Socket active at {ydo_sock}")
        elif shutil.which("ydotool"):
            table.add_row(
                "ydotool daemon",
                "INACTIVE",
                "Run 'systemctl --user enable --now ydotool' for scroll/clicks",
            )
        else:
            table.add_row("ydotool daemon", "MISSING", "Install ydotool for clicks/scroll")

    # Tray support
    table.add_row(
        "System Tray",
        "OK" if TrayController.is_supported() else "UNAVAILABLE",
        "Ready" if TrayController.is_supported() else "Install 'pystray' on Linux for tray icon",
    )

    # Cameras & selected camera probe
    cams = list_cameras()
    if cams:
        prefix = "/dev/video" if sys.platform.startswith("linux") else "cam #"
        cams_desc = ", ".join(f"{prefix}{i}: {n}" for i, n in cams)
        table.add_row("Webcams", "FOUND", cams_desc)
    try:
        cam_idx, cam_name = resolve_camera_index(camera, cams)
        cap = open_camera(cam_idx, cfg.frame_width, cfg.frame_height, cfg.target_fps)
        ok, frame = cap.read()
        cap.release()
        shape = f"{frame.shape[1]}x{frame.shape[0]}" if ok and frame is not None else "no frame"
        dev_str = f"/dev/video{cam_idx}" if sys.platform.startswith("linux") else f"#{cam_idx}"
        table.add_row("Selected Webcam", "OK", f"{dev_str} ({cam_name}, {shape})")
    except Exception as exc:  # noqa: BLE001
        table.add_row("Selected Webcam", "WARN", str(exc))

    # ONNX Runtime
    try:
        import onnxruntime as ort

        providers = ", ".join(ort.get_available_providers())
        table.add_row("ONNX Runtime", "OK", providers)
    except Exception as exc:  # noqa: BLE001
        table.add_row("ONNX Runtime", "ERROR", str(exc))

    # Model files & personal datasets
    for label, path in [
        ("MediaPipe Face", cfg.face_landmarker_path),
        ("MediaPipe Hand", cfg.hand_landmarker_path),
        ("GazeNet ONNX (Colab)", cfg.gazenet_onnx_path),
        ("PersonalGazeNet ONNX", cfg.personal_gazenet_onnx_path),
        ("GestureNet ONNX", cfg.gesturenet_onnx_path),
        ("Personal Gaze Data", cfg.personal_gaze_data_path),
        ("Personal Gesture Data", cfg.personal_gestures_data_path),
        ("Calibration Profile", cfg.calibration_path),
        ("Session Calibration", cfg.personal_session_calibration_path),
    ]:
        status = "READY" if path.exists() else "NOT FOUND"
        table.add_row(label, status, str(path))

    console.print(table)


@app.command("setup-models")
def setup_models(force: bool = typer.Option(False, help="Re-download MediaPipe .task models.")) -> None:
    """Download official MediaPipe FaceLandmarker and HandLandmarker .task bundles."""
    cfg = VisionConfig()
    console.print(f"[cyan]Downloading MediaPipe task models to {cfg.models_dir}...[/cyan]")
    face_p, hand_p = ensure_mediapipe_models(cfg.models_dir, force=force)
    console.print(f"[green]Ready:[/green]\n  - {face_p}\n  - {hand_p}")


def _warn_if_camera_off_center(calibrator: GazeCalibrator) -> None:
    if calibrator._mean is not None and len(calibrator._mean) >= 2:
        yaw_deg = abs(math.degrees(float(calibrator._mean[1])))
        if yaw_deg > 17.0:
            console.print(
                f"[yellow]Tip: Your webcam looks ~{yaw_deg:.0f}° off-center horizontally. "
                "Centering it above the monitor will make left/right tracking much more symmetric.[/yellow]"
            )


def _validate_mode(mode: str) -> str:
    m = mode.strip().lower()
    if m not in ("zones", "cursor"):
        raise typer.BadParameter("Mode must be 'zones' or 'cursor'.")
    return m


def _validate_grid(grid: str) -> tuple[int, int]:
    try:
        return parse_grid_spec(grid)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("calibrate")
def calibrate(
    camera: str = typer.Option(
        "auto",
        help="Camera index (e.g. '0') or name substring (e.g. 'Logitech').",
    ),
    legacy: bool = typer.Option(
        False,
        "--legacy",
        help="Force legacy 13-point v3 calibration even if PersonalGazeNet ONNX is available.",
    ),
    mock: bool = typer.Option(False, help="Use MockOSBackend instead of Hyprland."),
) -> None:
    """Run personal session edge calibration (12s for PersonalGazeNet) or legacy 13-point calibration."""
    cfg = VisionConfig()
    face_p, hand_p = ensure_mediapipe_models(cfg.models_dir)
    backend = create_os_backend(force_mock=mock)
    monitor = backend.get_primary_monitor()

    estimator = GazeEstimator(cfg.gazenet_onnx_path)
    personal_estimator = (
        PersonalGazeEstimator(cfg.personal_gazenet_onnx_path)
        if (cfg.personal_gazenet_onnx_path.exists() and not legacy)
        else None
    )
    cap, cam_idx, cam_name = _resolve_and_open_camera(camera, cfg)
    tracker = MediaPipeTracker(face_p, hand_p)

    if personal_estimator is not None:
        console.print(
            f"[cyan]Starting 12s 9-point edge calibration on {monitor.name} "
            f"({monitor.logical_width}x{monitor.logical_height}) using PersonalGazeNet ONNX "
            f"and /dev/video{cam_idx} ({cam_name})[/cyan]"
        )
        try:
            res_s = run_personal_session_calibration(
                cap, tracker, estimator, personal_estimator, monitor, cfg, backend=backend
            )
        finally:
            tracker.close()
            cap.release()

        if res_s is None:
            console.print("[yellow]Session calibration cancelled.[/yellow]")
            raise typer.Exit(1)

        sess_cal, s_metrics = res_s
        sess_cal.save(cfg.personal_session_calibration_path)
        console.print(
            f"[green]Session calibration saved to {cfg.personal_session_calibration_path}[/green]\n"
            f"  Samples: {s_metrics.num_samples}\n"
            f"  LOPO mean error: [bold]{s_metrics.mean_error_px:.1f} px[/bold] "
            f"(X err: {s_metrics.mean_error_x_px:.1f} px, Y err: {s_metrics.mean_error_y_px:.1f} px)\n"
            f"  Empirical sigma: ({s_metrics.sigma_x_norm:.3f}, {s_metrics.sigma_y_norm:.3f}) | "
            f"Gain=({s_metrics.gain_x:.2f}x, {s_metrics.gain_y:.2f}x) Offset=({s_metrics.offset_x:+.2f}, {s_metrics.offset_y:+.2f}) | "
            f"Span X=[{s_metrics.span_x[0]:.2f}, {s_metrics.span_x[1]:.2f}], Y=[{s_metrics.span_y[0]:.2f}, {s_metrics.span_y[1]:.2f}]"
        )
        return

    console.print(
        f"[cyan]Starting 13-point calibration on {monitor.name} "
        f"({monitor.logical_width}x{monitor.logical_height}) using mode "
        f"[bold]{estimator.feature_mode}[/bold] and camera /dev/video{cam_idx} ({cam_name})[/cyan]"
    )
    try:
        result = run_interactive_calibration(
            cap, tracker, estimator, monitor, cfg, backend=backend
        )
    finally:
        tracker.close()
        cap.release()

    if result is None:
        console.print("[yellow]Calibration cancelled.[/yellow]")
        raise typer.Exit(1)

    calibrator, metrics = result
    calibrator.save(cfg.calibration_path)
    console.print(
        f"[green]Calibration saved to {cfg.calibration_path}[/green]\n"
        f"  Samples: {metrics.num_samples}\n"
        f"  Leave-one-point-out mean error: [bold]{metrics.mean_error_px:.1f} px[/bold] "
        f"(X err: {metrics.mean_error_x_px:.1f} px, Y err: {metrics.mean_error_y_px:.1f} px, "
        f"{metrics.error_pct_width:.1f}% of screen width)"
    )
    _warn_if_camera_off_center(calibrator)


@app.command("run")
def run(
    camera: str | None = typer.Option(
        None,
        help="Camera index (e.g. '2') or name substring (default from vision_settings.json).",
    ),
    mode: str | None = typer.Option(
        None,
        "--mode",
        help="Gaze targeting mode: 'zones' or 'cursor'.",
    ),
    grid: str | None = typer.Option(
        None,
        "--grid",
        help="Zone grid spec (e.g. '6x4', '4x3', '3x3', '3x2', '10x5').",
    ),
    dry_run: bool | None = typer.Option(None, "--dry-run/--no-dry-run", help="Preview gaze & gestures without sending OS actions."),
    trace_cursor: bool | None = typer.Option(None, "--trace-cursor/--no-trace-cursor", help="Move real OS cursor to follow gaze live."),
    auto_focus: bool | None = typer.Option(None, "--auto-focus/--no-auto-focus", help="Automatically focus a window after gazing at it."),
    no_preview: bool = typer.Option(False, "--no-preview", help="Run headless without OpenCV HUD window."),
    window_mode: str | None = typer.Option(
        None,
        "--window-mode",
        help=f"Open window behavior ({', '.join(VALID_WINDOW_MODES)}).",
    ),
    pinch_sensitivity: str | None = typer.Option(
        None,
        "--pinch-sensitivity",
        help=f"Pinch detection strictness ({', '.join(VALID_PINCH_SENSITIVITIES)}).",
    ),
    always_on_top: bool | None = typer.Option(
        None,
        "--always-on-top/--no-always-on-top",
        help="Keep HUD preview window above other windows.",
    ),
    tray: bool = typer.Option(
        True,
        "--tray/--no-tray",
        help="Enable system tray icon when supported (hide HUD with 'h' or window close).",
    ),
    mock: bool = typer.Option(False, "--mock", help="Force MockOSBackend (for testing without OS IPC)."),
    calibration_file: Path | None = typer.Option(None, help="Custom path to calibration_profile.json."),
) -> None:
    """Start real-time Look + Pinch OS control."""
    cfg = VisionConfig()
    if calibration_file is not None:
        cfg.calibration_path = calibration_file

    app_settings = AppSettings.load_or_default(cfg.settings_path)
    if camera is not None:
        app_settings.camera = camera
    if mode is not None:
        app_settings.mode = _validate_mode(mode)
    if grid is not None:
        cols_g, rows_g = _validate_grid(grid)
        app_settings.grid = f"{cols_g}x{rows_g}"
    if dry_run is not None:
        app_settings.dry_run = dry_run
    if trace_cursor is not None:
        app_settings.trace_cursor = trace_cursor
    if auto_focus is not None:
        app_settings.auto_focus_on_gaze = auto_focus
    if no_preview:
        app_settings.window_mode = "headless"
    elif window_mode is not None:
        app_settings.window_mode = window_mode
    if pinch_sensitivity is not None:
        app_settings.pinch_sensitivity = pinch_sensitivity
    if always_on_top is not None:
        app_settings.hud_always_on_top = always_on_top

    try:
        app_settings.validate()
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    app_settings.apply_to_config(cfg)
    cur_mode = app_settings.mode
    cols, rows = _validate_grid(app_settings.grid)
    cur_trace_cursor = app_settings.trace_cursor

    face_p, hand_p = ensure_mediapipe_models(cfg.models_dir)
    backend = create_os_backend(dry_run=cfg.dry_run, force_mock=mock)
    monitor = backend.get_primary_monitor()
    estimator = GazeEstimator(cfg.gazenet_onnx_path)
    personal_estimator = (
        PersonalGazeEstimator(cfg.personal_gazenet_onnx_path)
        if cfg.personal_gazenet_onnx_path.exists()
        else None
    )

    cap, cam_idx, cam_name = _resolve_and_open_camera(app_settings.camera, cfg)
    dev_str = f"/dev/video{cam_idx}" if sys.platform.startswith("linux") else f"camera #{cam_idx}"
    console.print(f"[cyan]Using {dev_str} ({cam_name}) | Pinch={app_settings.pinch_sensitivity} | Window={app_settings.window_mode}[/cyan]")
    tracker = MediaPipeTracker(face_p, hand_p)

    # Load optional session calibration (never auto-launched; press 'c' or run `vision calibrate` if desired)
    calibrator: GazeCalibrator | None = None
    session_calibrator: PersonalSessionCalibrator | None = None
    use_session_cal = False
    if personal_estimator is not None:
        console.print(f"[green]Loaded {personal_estimator.feature_mode} (camera-specific neural gaze model!)[/green]")
        if cfg.personal_session_calibration_path.exists():
            loaded_s = PersonalSessionCalibrator.load(cfg.personal_session_calibration_path)
            if (
                loaded_s.screen_width == monitor.logical_width
                and loaded_s.screen_height == monitor.logical_height
            ):
                session_calibrator = loaded_s
                use_session_cal = True
                console.print("[green]Loaded personal session edge calibration (press '0' to toggle).[/green]")
    elif cfg.calibration_path.exists():
        loaded = GazeCalibrator.load(cfg.calibration_path)
        if loaded.version == 3 and loaded.feature_mode == estimator.feature_mode and loaded.feature_dim == 10:
            calibrator = loaded
            console.print(f"[green]Loaded calibration v3 ({loaded.feature_mode})[/green]")
        else:
            console.print(
                f"[yellow]Calibration profile (v{loaded.version}, {loaded.feature_mode}, dim={loaded.feature_dim}) "
                f"is outdated for {estimator.feature_mode}. Running fresh v3 calibration...[/yellow]"
            )

    if personal_estimator is None and calibrator is None:
        res = run_interactive_calibration(
            cap, tracker, estimator, monitor, cfg, backend=backend
        )
        if res is None:
            tracker.close()
            cap.release()
            raise typer.Exit(1)
        calibrator, metrics = res
        calibrator.save(cfg.calibration_path)
        console.print(
            f"[green]Calibrated! Mean error: {metrics.mean_error_px:.1f} px "
            f"(X err: {metrics.mean_error_x_px:.1f} px, Y err: {metrics.mean_error_y_px:.1f} px)[/green]"
        )
        _warn_if_camera_off_center(calibrator)

    gaze_filter = ScreenGazeFilter(
        screen_width=monitor.logical_width,
        screen_height=monitor.logical_height,
        min_cutoff=cfg.gaze_min_cutoff,
        beta=cfg.gaze_beta,
        d_cutoff=cfg.gaze_d_cutoff,
        deadzone_px=cfg.gaze_deadzone_px,
    )
    zone_grid = ZoneGrid(monitor.logical_width, monitor.logical_height, cols=cols, rows=rows)
    zone_classifier = ZoneGazeClassifier(
        grid=zone_grid,
        sigma_x_norm=session_calibrator.sigma_x_norm if session_calibrator is not None else None,
        sigma_y_norm=session_calibrator.sigma_y_norm if session_calibrator is not None else None,
        switch_dwell_ms=cfg.zone_switch_dwell_ms,
    )
    window_binder = WindowZoneBinder(
        grid=zone_grid,
        monitor_x=monitor.x,
        monitor_y=monitor.y,
        switch_dwell_ms=cfg.zone_switch_dwell_ms,
    )
    bindings = GestureBindings.load_or_default(cfg.gesture_bindings_path)
    controller = VisionController(backend=backend, config=cfg, bindings=bindings)
    if app_settings.start_paused:
        controller.toggle_pause(time.monotonic())
    active_gaze_mode = (
        personal_estimator.feature_mode if personal_estimator is not None else estimator.feature_mode
    )
    backend_desc = (
        "HyprlandBackend (Lua IPC)"
        if (isinstance(backend, HyprlandBackend) and backend._is_lua_ipc())
        else type(backend).__name__
    )

    hud_visible = app_settings.window_mode == "compact_hud"
    hud_created = False
    prev_topmost: bool | None = None
    topmost_retries = 0
    tray_quit_requested = False
    tray_pause_requested = False

    def _tray_toggle_hud() -> None:
        nonlocal hud_visible
        hud_visible = not hud_visible

    def _tray_toggle_pause() -> None:
        nonlocal tray_pause_requested
        tray_pause_requested = True

    def _tray_quit() -> None:
        nonlocal tray_quit_requested
        tray_quit_requested = True

    tray_ctrl = TrayController(
        callbacks=TrayCallbacks(
            on_toggle_hud=_tray_toggle_hud,
            on_toggle_pause=_tray_toggle_pause,
            on_restore_minimized=backend.restore_minimized,
            on_quit=_tray_quit,
        ),
        tooltip="Vision OS Control",
    )
    tray_active = bool(
        tray
        and app_settings.window_mode != "headless"
        and TrayController.is_supported()
        and tray_ctrl.start()
    )
    if tray_active:
        tray_ctrl.update_status("paused" if controller.paused else ("dry_run" if cfg.dry_run else "running"))

    def _filter_monitor_windows() -> list:
        ext = filter_external_windows(backend.get_windows())
        mx0, my0 = monitor.x, monitor.y
        mx1, my1 = mx0 + monitor.logical_width, my0 + monitor.logical_height
        return [
            w
            for w in ext
            if w.monitor_id == monitor.id
            or (mx0 <= w.center[0] < mx1 and my0 <= w.center[1] < my1)
        ]

    console.print(
        f"[bold cyan]Vision running![/bold cyan] Backend=[bold]{backend_desc}[/bold] on "
        f"[bold]{monitor.name}[/bold] ({monitor.logical_width}x{monitor.logical_height} at {monitor.x},{monitor.y}) | "
        f"Mode=[bold]{cur_mode}[/bold] ({cols}x{rows}={zone_grid.count} zones)\n"
        "  Hotkeys in HUD: [bold]h[/bold]=hide-HUD  [bold]c[/bold]=recalibrate  [bold]0[/bold]=cal-on/off  [bold]g[/bold]=grid  "
        "[bold]m[/bold]=mode  [bold]t[/bold]=trace-cursor  [bold]p[/bold]=pause  [bold]f[/bold]=auto-focus  [bold]d[/bold]=dry-run  [bold]q[/bold]=quit"
    )

    last_win_poll = 0.0
    windows = _filter_monitor_windows()
    last_raw_xy: tuple[float, float] | None = None
    last_gaze_xy: tuple[float, float] | None = None
    last_zone_update: ZoneUpdate | None = None
    last_win_zone: WindowZoneUpdate | None = None
    prev_t = time.monotonic()
    fps = 30.0
    mouse_guard = MouseYieldGuard()

    try:
        while not tray_quit_requested:
            ok, frame = cap.read()
            if not ok:
                continue
            if cfg.mirror_camera:
                frame = cv2.flip(frame, 1)

            now = time.monotonic()
            if tray_pause_requested:
                tray_pause_requested = False
                controller.toggle_pause(now)
                if tray_active:
                    tray_ctrl.update_status("paused" if controller.paused else ("dry_run" if cfg.dry_run else "running"))
            dt = max(now - prev_t, 1e-4)
            fps = 0.9 * fps + 0.1 * (1.0 / dt)
            prev_t = now

            if now - last_win_poll >= 1.0 / cfg.window_poll_hz:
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
                    feat = build_calibration_features(face, pred)
                    raw_x, raw_y = calibrator.predict(feat)

                last_raw_xy = (raw_x, raw_y)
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

            state = controller.step(last_gaze_xy, hand, windows, now, snap_override=snap_override)

            if cur_trace_cursor and not state.paused and last_gaze_xy is not None:
                target_xy = (int(last_gaze_xy[0]), int(last_gaze_xy[1]))
                if mouse_guard.should_move_cursor(backend.get_cursor_position(), target_xy, now):
                    backend.move_cursor(*target_xy)
            else:
                mouse_guard.reset()

            if hud_visible:
                hud_mode_label = (
                    f"{active_gaze_mode} | zones {cols}x{rows} (win-bind)"
                    if cur_mode == "zones"
                    else f"{active_gaze_mode} | cursor"
                )
                hud = render_hud_frame(
                    bgr_frame=frame,
                    face=face,
                    hand=hand,
                    state=state,
                    windows=windows,
                    monitor=monitor,
                    feature_mode=hud_mode_label,
                    dry_run=cfg.dry_run,
                    fps=fps,
                    trace_cursor=cur_trace_cursor,
                    window_zone_update=last_win_zone if cur_mode == "zones" else None,
                    zone_grid=zone_grid if cur_mode == "zones" else None,
                )
                if not hud_created:
                    cv2.namedWindow(HUD_WINDOW_TITLE, cv2.WINDOW_NORMAL)
                    hud_created = True
                    prev_topmost = None
                    topmost_retries = 0
                cv2.imshow(HUD_WINDOW_TITLE, hud)
                if prev_topmost != cfg.hud_always_on_top:
                    try:
                        cv2.setWindowProperty(
                            HUD_WINDOW_TITLE,
                            cv2.WND_PROP_TOPMOST,
                            1.0 if cfg.hud_always_on_top else 0.0,
                        )
                    except cv2.error:
                        pass
                    applied = backend.set_window_topmost_by_title(HUD_WINDOW_TITLE, cfg.hud_always_on_top)
                    if not applied and isinstance(backend, HyprlandBackend) and topmost_retries < 45:
                        topmost_retries += 1
                    else:
                        prev_topmost = cfg.hud_always_on_top
                        topmost_retries = 0
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    break
                elif key == ord("h"):
                    hud_visible = False
                elif key == ord("p"):
                    controller.toggle_pause(now)
                    if tray_active:
                        tray_ctrl.update_status("paused" if controller.paused else ("dry_run" if cfg.dry_run else "running"))
                elif key == ord("t"):
                    cur_trace_cursor = not cur_trace_cursor
                elif key == ord("f"):
                    cfg.auto_focus_on_gaze = not cfg.auto_focus_on_gaze
                elif key == ord("d"):
                    cfg.dry_run = not cfg.dry_run
                    if isinstance(backend, HyprlandBackend):
                        backend.dry_run = cfg.dry_run
                    elif hasattr(backend, "dry_run"):
                        setattr(backend, "dry_run", cfg.dry_run)
                    if tray_active:
                        tray_ctrl.update_status("paused" if controller.paused else ("dry_run" if cfg.dry_run else "running"))
                elif key == ord("m"):
                    cur_mode = "cursor" if cur_mode == "zones" else "zones"
                    zone_classifier.reset()
                    window_binder.reset()
                    gaze_filter.reset()
                    last_zone_update = None
                    last_win_zone = None
                    console.print(f"[cyan]Switched mode -> {cur_mode} ({cols}x{rows})[/cyan]")
                elif key == ord("0"):
                    use_session_cal = not use_session_cal
                    active_cal = session_calibrator if use_session_cal else None
                    zone_classifier = ZoneGazeClassifier(
                        grid=zone_grid,
                        sigma_x_norm=active_cal.sigma_x_norm if active_cal is not None else None,
                        sigma_y_norm=active_cal.sigma_y_norm if active_cal is not None else None,
                        switch_dwell_ms=cfg.zone_switch_dwell_ms,
                    )
                    window_binder.reset()
                    gaze_filter.reset()
                    last_zone_update = None
                    last_win_zone = None
                    console.print(f"[cyan]Session calibration -> {'ON' if (use_session_cal and session_calibrator is not None) else 'OFF'}[/cyan]")
                elif key == ord("g"):
                    cols, rows = next_grid_preset(cols, rows)
                    zone_grid = ZoneGrid(monitor.logical_width, monitor.logical_height, cols=cols, rows=rows)
                    active_cal = session_calibrator if use_session_cal else None
                    zone_classifier = ZoneGazeClassifier(
                        grid=zone_grid,
                        sigma_x_norm=active_cal.sigma_x_norm if active_cal is not None else None,
                        sigma_y_norm=active_cal.sigma_y_norm if active_cal is not None else None,
                        switch_dwell_ms=cfg.zone_switch_dwell_ms,
                    )
                    window_binder = WindowZoneBinder(
                        grid=zone_grid,
                        monitor_x=monitor.x,
                        monitor_y=monitor.y,
                        switch_dwell_ms=cfg.zone_switch_dwell_ms,
                    )
                    last_zone_update = None
                    last_win_zone = None
                    console.print(f"[cyan]Zone grid -> {cols}x{rows} ({zone_grid.count} zones)[/cyan]")
                elif key == ord("c"):
                    if personal_estimator is not None:
                        res_s = run_personal_session_calibration(
                            cap, tracker, estimator, personal_estimator, monitor, cfg, backend=backend
                        )
                        if res_s is not None:
                            session_calibrator, s_metrics = res_s
                            use_session_cal = True
                            session_calibrator.save(cfg.personal_session_calibration_path)
                            zone_classifier = ZoneGazeClassifier(
                                grid=zone_grid,
                                sigma_x_norm=session_calibrator.sigma_x_norm,
                                sigma_y_norm=session_calibrator.sigma_y_norm,
                                switch_dwell_ms=cfg.zone_switch_dwell_ms,
                            )
                            window_binder.reset()
                            gaze_filter.reset()
                            last_zone_update = None
                            last_win_zone = None
                            console.print(
                                f"[green]Session recalibrated: {s_metrics.mean_error_px:.1f} px "
                                f"(X err: {s_metrics.mean_error_x_px:.1f} px, Y err: {s_metrics.mean_error_y_px:.1f} px) | "
                                f"Gain=({s_metrics.gain_x:.2f}x, {s_metrics.gain_y:.2f}x) Offset=({s_metrics.offset_x:+.2f}, {s_metrics.offset_y:+.2f})[/green]"
                            )
                    else:
                        res = run_interactive_calibration(
                            cap, tracker, estimator, monitor, cfg, backend=backend
                        )
                        if res is not None:
                            calibrator, metrics = res
                            calibrator.save(cfg.calibration_path)
                            zone_classifier.reset()
                            window_binder.reset()
                            gaze_filter.reset()
                            last_zone_update = None
                            last_win_zone = None
                            console.print(
                                f"[green]Recalibrated: {metrics.mean_error_px:.1f} px "
                                f"(X err: {metrics.mean_error_x_px:.1f} px, Y err: {metrics.mean_error_y_px:.1f} px)[/green]"
                            )
                else:
                    try:
                        if cv2.getWindowProperty(HUD_WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1.0:
                            if app_settings.close_to_tray and tray_active:
                                hud_visible = False
                            else:
                                break
                    except cv2.error:
                        pass
            else:
                if hud_created:
                    try:
                        cv2.destroyWindow(HUD_WINDOW_TITLE)
                        cv2.waitKey(1)
                    except cv2.error:
                        pass
                    hud_created = False
                    prev_topmost = None
                time.sleep(0.002)
    finally:
        if tray_active:
            tray_ctrl.stop()
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()


@app.command("test-gaze")
def test_gaze(
    camera: str = typer.Option(
        "auto",
        help="Camera index (e.g. '0') or name substring (e.g. 'Logitech').",
    ),
    grid: str = typer.Option(
        "6x4",
        "--grid",
        help="Zone grid spec (e.g. '6x4' for 24 zones, '4x3', '3x3', '3x2', '10x5').",
    ),
    mode: str = typer.Option(
        "zones",
        "--mode",
        help="Gaze targeting mode: 'zones' (static anchors) or 'cursor' (continuous).",
    ),
    recalibrate: bool = typer.Option(
        False,
        "--recalibrate",
        help="Run a fresh 12-second 9-point edge calibration before launching the sandbox.",
    ),
    window_bind: bool = typer.Option(
        False,
        "--window-bind/--no-window-bind",
        help="Dynamically bind grid blocks to desktop windows (can also toggle live with 'w').",
    ),
    mock: bool = typer.Option(False, "--mock", help="Force MockOSBackend."),
    calibration_file: Path | None = typer.Option(None, help="Custom path to calibration_profile.json."),
) -> None:
    """Launch fullscreen static-zone (default 24 zones = 6x4) + gesture sandbox."""
    cur_mode = _validate_mode(mode)
    cols, rows = _validate_grid(grid)
    cfg = VisionConfig(default_gaze_mode=cur_mode, default_zone_grid=f"{cols}x{rows}")
    if calibration_file is not None:
        cfg.calibration_path = calibration_file

    face_p, hand_p = ensure_mediapipe_models(cfg.models_dir)
    backend = create_os_backend(dry_run=False, force_mock=mock)
    monitor = backend.get_primary_monitor()
    estimator = GazeEstimator(cfg.gazenet_onnx_path)
    cap, cam_idx, cam_name = _resolve_and_open_camera(camera, cfg)
    console.print(
        f"[cyan]Sandbox ({cur_mode}, {cols}x{rows}={cols*rows} zones) using /dev/video{cam_idx} ({cam_name}) on {monitor.name}[/cyan]"
    )
    tracker = MediaPipeTracker(face_p, hand_p)

    try:
        personal_estimator = (
            PersonalGazeEstimator(cfg.personal_gazenet_onnx_path)
            if cfg.personal_gazenet_onnx_path.exists()
            else None
        )
        calibrator: GazeCalibrator | None = None
        session_calibrator: PersonalSessionCalibrator | None = None

        if personal_estimator is not None:
            console.print(f"[green]Using {personal_estimator.feature_mode} in sandbox![/green]")
            if recalibrate:
                console.print("[cyan]Running 14-second 9-point edge calibration...[/cyan]")
                res_s = run_personal_session_calibration(
                    cap, tracker, estimator, personal_estimator, monitor, cfg, backend=backend
                )
                if res_s is None:
                    console.print("[yellow]Session calibration cancelled.[/yellow]")
                    raise typer.Exit(1)
                session_calibrator, s_metrics = res_s
                session_calibrator.save(cfg.personal_session_calibration_path)
                console.print(
                    f"[green]Session Edge Calibration OK: {s_metrics.mean_error_px:.1f} px "
                    f"(X err: {s_metrics.mean_error_x_px:.1f} px, Y err: {s_metrics.mean_error_y_px:.1f} px) | "
                    f"Gain=({s_metrics.gain_x:.2f}x, {s_metrics.gain_y:.2f}x) Offset=({s_metrics.offset_x:+.2f}, {s_metrics.offset_y:+.2f}) | "
                    f"Span X=[{s_metrics.span_x[0]:.2f}, {s_metrics.span_x[1]:.2f}], Y=[{s_metrics.span_y[0]:.2f}, {s_metrics.span_y[1]:.2f}][/green]"
                )
            elif cfg.personal_session_calibration_path.exists():
                loaded_s = PersonalSessionCalibrator.load(cfg.personal_session_calibration_path)
                if (
                    loaded_s.screen_width == monitor.logical_width
                    and loaded_s.screen_height == monitor.logical_height
                ):
                    session_calibrator = loaded_s
                    console.print(f"[green]Loaded session calibration (press '0' to toggle ON/OFF).[/green]")
        elif cfg.calibration_path.exists() and not recalibrate:
            loaded = GazeCalibrator.load(cfg.calibration_path)
            if loaded.version == 3 and loaded.feature_mode == estimator.feature_mode and loaded.feature_dim == 10:
                calibrator = loaded

        if personal_estimator is None and calibrator is None:
            res = run_interactive_calibration(
                cap, tracker, estimator, monitor, cfg, backend=backend
            )
            if res is None:
                raise typer.Exit(1)
            calibrator, metrics = res
            calibrator.save(cfg.calibration_path)
            console.print(
                f"[green]Calibrated! Mean error: {metrics.mean_error_px:.1f} px "
                f"(X err: {metrics.mean_error_x_px:.1f} px, Y err: {metrics.mean_error_y_px:.1f} px)[/green]"
            )

        gaze_filter = ScreenGazeFilter(
            screen_width=monitor.logical_width,
            screen_height=monitor.logical_height,
            min_cutoff=cfg.gaze_min_cutoff,
            beta=cfg.gaze_beta,
            d_cutoff=cfg.gaze_d_cutoff,
            deadzone_px=cfg.gaze_deadzone_px,
        )
        bindings = GestureBindings.load_or_default(cfg.gesture_bindings_path)
        app_settings = AppSettings.load_or_default(cfg.settings_path)
        app_settings.apply_to_config(cfg)
        gesture_engine = GestureEngine(
            config=cfg,
            onnx_path=cfg.gesturenet_onnx_path,
            bindings=bindings,
        )
        run_fullscreen_gaze_test(
            cap=cap,
            tracker=tracker,
            gaze_estimator=estimator,
            calibrator=calibrator,
            gaze_filter=gaze_filter,
            gesture_engine=gesture_engine,
            monitor=monitor,
            config=cfg,
            backend=backend,
            personal_estimator=personal_estimator,
            grid_spec=f"{cols}x{rows}",
            mode=cur_mode,
            session_calibrator=session_calibrator,
            window_bind=window_bind,
            bindings=bindings,
        )
    finally:
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()


@app.command("collect-gaze")
def collect_gaze(
    camera: str = typer.Option(
        "auto",
        help="Camera index (e.g. '0') or name substring (e.g. 'Logitech').",
    ),
    sessions: int = typer.Option(
        4,
        "--sessions",
        help="Number of guided posture rounds (~45s each, ~2,600+ frames for 4 rounds).",
    ),
    append: bool = typer.Option(
        False,
        "--append",
        help="Append new rounds to existing v2 personal_gaze.npz instead of overwriting.",
    ),
    pursuit_seconds: float = typer.Option(
        20.0,
        "--pursuit-seconds",
        help="Duration of smooth pursuit per round in seconds (0 to skip pursuit).",
    ),
    head_sweep: bool = typer.Option(
        False,
        "--head-sweep",
        help="Add 9-dot Fixation-under-Head-Motion phase (~50s) to teach 3D posture invariance.",
    ),
    head_sweep_seconds: float = typer.Option(
        5.0,
        "--head-sweep-seconds",
        help="Recording seconds per head-sweep anchor dot.",
    ),
    mock: bool = typer.Option(False, "--mock", help="Force MockOSBackend."),
) -> None:
    """Record multi-pose 1080p personal gaze dataset (24 6x4 dots + pursuit + optional head-sweep) into v2 .npz."""
    cfg = VisionConfig()
    face_p, hand_p = ensure_mediapipe_models(cfg.models_dir)
    backend = create_os_backend(dry_run=True, force_mock=mock)
    monitor = backend.get_primary_monitor()
    estimator = GazeEstimator(cfg.gazenet_onnx_path)
    cap, cam_idx, cam_name = _resolve_and_open_camera(camera, cfg)
    console.print(
        f"[cyan]Collecting gaze v2 data ({sessions} posture round(s), head_sweep={head_sweep}, append={append}) "
        f"on /dev/video{cam_idx} ({cam_name}) @ {cfg.frame_width}x{cfg.frame_height}...[/cyan]"
    )
    tracker = MediaPipeTracker(face_p, hand_p)

    try:
        out_path = collect_personal_gaze_dataset(
            cap=cap,
            tracker=tracker,
            gaze_estimator=estimator,
            monitor=monitor,
            config=cfg,
            backend=backend,
            pursuit_seconds=pursuit_seconds,
            sessions=sessions,
            append=append,
            head_sweep=head_sweep,
            head_sweep_seconds=head_sweep_seconds,
        )
    finally:
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()

    if out_path is None:
        console.print("[yellow]Gaze collection cancelled.[/yellow]")
        raise typer.Exit(1)

    import numpy as np

    with np.load(out_path, allow_pickle=False) as data:
        n_samples = len(data["target_xy"])
        n_sess = len(np.unique(data["session_ids"])) if "session_ids" in data.files else 1
        stages = data["stage_ids"] if "stage_ids" in data.files else np.zeros(n_samples, dtype=np.int32)
        n_static = int(np.sum(stages == 0))
        n_pursuit = int(np.sum(stages == 1))
        n_sweep = int(np.sum(stages == 2))
        face_shape = data["face"].shape if "face" in data.files else None
        meta_shape = data["meta"].shape
    size_mb = out_path.stat().st_size / 1e6
    console.print(
        f"[green]Saved {n_samples:,} gaze samples ({n_sess} session(s)) to {out_path} ({size_mb:.2f} MB)[/green]\n"
        f"  stages: static={n_static:,}, pursuit={n_pursuit:,}, head_sweep={n_sweep:,} | face={face_shape}, meta={meta_shape}"
    )


@app.command("collect-gestures")
def collect_gestures(
    camera: str = typer.Option(
        "auto",
        help="Camera index (e.g. '0') or name substring (e.g. 'Logitech').",
    ),
) -> None:
    """Record ~55s personal hand gesture dataset (including idle_relaxed) for GestureNet."""
    cfg = VisionConfig()
    face_p, hand_p = ensure_mediapipe_models(cfg.models_dir)
    cap, cam_idx, cam_name = _resolve_and_open_camera(camera, cfg)
    console.print(f"[cyan]Collecting hand gesture data on /dev/video{cam_idx} ({cam_name})...[/cyan]")
    tracker = MediaPipeTracker(face_p, hand_p)

    try:
        out_path = collect_personal_gestures_dataset(cap=cap, tracker=tracker, config=cfg)
    finally:
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()

    if out_path is None:
        console.print("[yellow]Gesture collection cancelled.[/yellow]")
        raise typer.Exit(1)

    import numpy as np

    with np.load(out_path) as data:
        labels = data["labels"]
        names = data["class_names"]
        counts = {str(names[i]): int(np.sum(labels == i)) for i in range(len(names))}
    console.print(f"[green]Saved {len(labels):,} gesture frames to {out_path}[/green]\n  Counts: {counts}")


@app.command("bindings")
def bindings_cmd(
    set_item: list[str] = typer.Option(
        None,
        "--set",
        help="Override a gesture binding as 'gesture=action' (repeatable).",
    ),
    disable: list[str] = typer.Option(
        None,
        "--disable",
        help="Disable a gesture so it does nothing (repeatable, sets action=none).",
    ),
    disable_all: bool = typer.Option(
        False,
        "--disable-all",
        help="Disable every gesture (set all actions to none).",
    ),
    preset: str | None = typer.Option(
        None,
        "--preset",
        help="Apply built-in preset: 'windows' or 'hyprland'.",
    ),
    reset: bool = typer.Option(
        False,
        "--reset",
        help="Reset all gesture bindings to default Windows-friendly presets.",
    ),
) -> None:
    """View, customize, or disable gesture -> OS action bindings saved in gesture_bindings.json."""
    cfg = VisionConfig()
    bpath = cfg.gesture_bindings_path
    gb = GestureBindings.load_or_default(bpath)
    changed = False

    if reset:
        gb.reset_defaults()
        changed = True

    if preset is not None:
        try:
            gb.apply_preset(preset)
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
        changed = True

    if disable_all:
        gb.disable_all()
        changed = True

    if disable:
        for g_str in disable:
            try:
                gb.disable(g_str.strip())
            except ValueError as exc:
                raise typer.BadParameter(str(exc)) from exc
            changed = True

    if set_item:
        for spec in set_item:
            if "=" not in spec:
                raise typer.BadParameter(f"Expected 'gesture=action', got '{spec}'.")
            g_str, a_str = spec.split("=", 1)
            try:
                gb.set_binding(g_str.strip(), a_str.strip())
            except ValueError as exc:
                raise typer.BadParameter(str(exc)) from exc
            changed = True

    if changed:
        gb.save(bpath)
        console.print(f"[green]Saved gesture bindings to {bpath}[/green]")

    table = Table(title=f"Gesture Bindings ({bpath.name})")
    table.add_column("Gesture", style="cyan")
    table.add_column("Status")
    table.add_column("Action", style="green")
    table.add_column("How to trigger / Effect")
    for gid in GestureId:
        aid = gb.get_action(gid)
        enabled = aid != ActionId.NONE
        status_str = "[green]ON[/green]" if enabled else "[yellow]DISABLED[/yellow]"
        action_str = aid.value if enabled else "[dim]none[/dim]"
        table.add_row(
            gid.value,
            status_str,
            action_str,
            f"{GESTURE_DESCRIPTIONS[gid]}  ->  {ACTION_DESCRIPTIONS[aid]}",
        )
    console.print(table)
    console.print("[dim]Tip: disable any gesture with `vision bindings --disable <gesture>` or set `gesture=none`.[/dim]")
    console.print("[dim]Available actions: " + ", ".join(a.value for a in ActionId) + "[/dim]")


@app.command("settings")
def settings_cmd(
    window_mode: str | None = typer.Option(
        None,
        "--window-mode",
        help=f"Open window behavior ({', '.join(VALID_WINDOW_MODES)}).",
    ),
    pinch_sensitivity: str | None = typer.Option(
        None,
        "--pinch-sensitivity",
        help=f"Pinch strictness ({', '.join(VALID_PINCH_SENSITIVITIES)}).",
    ),
    close_to_tray: bool | None = typer.Option(
        None,
        "--close-to-tray/--no-close-to-tray",
        help="Hide window to system tray instead of quitting on close.",
    ),
    minimize_to_tray: bool | None = typer.Option(
        None,
        "--minimize-to-tray/--no-minimize-to-tray",
        help="Hide Control Center to system tray when minimized.",
    ),
    always_on_top: bool | None = typer.Option(
        None,
        "--always-on-top/--no-always-on-top",
        help="Keep HUD window always on top.",
    ),
    auto_focus: bool | None = typer.Option(
        None,
        "--auto-focus/--no-auto-focus",
        help="Auto-focus window when gazing at it.",
    ),
    dry_run: bool | None = typer.Option(
        None,
        "--dry-run/--no-dry-run",
        help="Start in dry-run preview mode.",
    ),
    trace_cursor: bool | None = typer.Option(
        None,
        "--trace-cursor/--no-trace-cursor",
        help="Move OS cursor to follow gaze.",
    ),
    grid: str | None = typer.Option(None, "--grid", help="Default zone grid (e.g. 6x4)."),
    mode: str | None = typer.Option(None, "--mode", help="Default targeting mode ('zones' or 'cursor')."),
    camera: str | None = typer.Option(None, "--camera", help="Default camera index/name or 'auto'."),
    scroll_inertia: float | None = typer.Option(
        None,
        "--scroll-inertia",
        help="Scroll inertia / coasting [0.0=off .. 0.95=high].",
    ),
    reset: bool = typer.Option(False, "--reset", help="Reset vision_settings.json to defaults."),
) -> None:
    """View or configure persistent application behavior settings (vision_settings.json)."""
    cfg = VisionConfig()
    spath = cfg.settings_path
    s = AppSettings() if reset else AppSettings.load_or_default(spath)
    changed = bool(reset)

    updates = {
        "window_mode": window_mode,
        "pinch_sensitivity": pinch_sensitivity,
        "close_to_tray": close_to_tray,
        "minimize_to_tray": minimize_to_tray,
        "hud_always_on_top": always_on_top,
        "auto_focus_on_gaze": auto_focus,
        "dry_run": dry_run,
        "trace_cursor": trace_cursor,
        "grid": grid,
        "mode": mode,
        "camera": camera,
        "scroll_inertia": scroll_inertia,
    }
    for attr, val in updates.items():
        if val is not None:
            setattr(s, attr, val)
            changed = True

    try:
        s.validate()
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    if changed:
        s.save(spath)
        console.print(f"[green]Saved settings to {spath}[/green]")

    table = Table(title=f"Vision Settings ({spath.name})")
    table.add_column("Setting", style="cyan")
    table.add_column("Value", style="green")
    for k, v in s.to_dict().items():
        table.add_row(k, str(v))
    console.print(table)


@app.command("ui")
def ui_cmd(
    start: bool = typer.Option(False, "--start", help="Immediately start gaze & gesture tracking on launch."),
    tray: bool = typer.Option(False, "--tray", help="Start minimized in system tray (when supported)."),
) -> None:
    """Launch desktop Control Center GUI for bindings, pinch tuning, and tray/window behavior."""
    from vision.app_gui import launch_desktop_app

    launch_desktop_app(start_running=start, start_in_tray=tray)


@app.command("app")
def app_alias_cmd(
    start: bool = typer.Option(False, "--start", help="Immediately start gaze & gesture tracking on launch."),
    tray: bool = typer.Option(False, "--tray", help="Start minimized in system tray (when supported)."),
) -> None:
    """Alias for `vision ui` — launch desktop Control Center GUI."""
    from vision.app_gui import launch_desktop_app

    launch_desktop_app(start_running=start, start_in_tray=tray)


@app.command("restore-minimized")
def restore_minimized_cmd(
    mock: bool = typer.Option(False, "--mock", help="Force MockOSBackend."),
) -> None:
    """Restore minimized windows (Hyprland special:vision_minimized or last minimized Windows HWND)."""
    backend = create_os_backend(dry_run=False, force_mock=mock)
    ok = backend.restore_minimized()
    if ok:
        if sys.platform == "win32":
            console.print("[green]Restored last minimized window.[/green]")
        else:
            console.print("[green]Toggled Hyprland special workspace: special:vision_minimized[/green]")
    else:
        console.print("[yellow]No minimized window to restore or OS backend unavailable.[/yellow]")
        raise typer.Exit(1)


@app.command("contribute")
def contribute_cmd(
    kind: str = typer.Option(
        "all",
        "--kind",
        help="What to record: 'all' (gaze + gestures), 'gaze', or 'gestures' (skeleton only, no images).",
    ),
    camera: str = typer.Option(
        "auto",
        help="Camera index (e.g. '0') or name substring (e.g. 'Logitech').",
    ),
    sessions: int = typer.Option(
        4,
        "--sessions",
        help="Number of guided gaze posture rounds (~45s each).",
    ),
    pursuit_seconds: float = typer.Option(
        20.0,
        "--pursuit-seconds",
        help="Duration of smooth pursuit per gaze round in seconds.",
    ),
    head_sweep: bool = typer.Option(
        True,
        "--head-sweep/--no-head-sweep",
        help="Include 9-dot Fixation-under-Head-Motion gaze phase.",
    ),
    head_sweep_seconds: float = typer.Option(
        5.0,
        "--head-sweep-seconds",
        help="Recording seconds per head-sweep anchor dot.",
    ),
    camera_mount: str | None = typer.Option(
        None,
        "--camera-mount",
        help=f"Webcam placement ({', '.join(VALID_CAMERA_MOUNTS)}).",
    ),
    screen_diagonal: float | None = typer.Option(
        None,
        "--screen-diagonal",
        help="Monitor diagonal size in inches (e.g. 24.0, 27.0, 15.6).",
    ),
    glasses: str | None = typer.Option(
        None,
        "--glasses",
        help=f"Eyewear ({', '.join(VALID_GLASSES)}).",
    ),
    lighting: str | None = typer.Option(
        None,
        "--lighting",
        help=f"Room lighting ({', '.join(VALID_LIGHTING)}).",
    ),
    output_dir: Path | None = typer.Option(
        None,
        "--output-dir",
        help="Directory for local contributor exports (default: data/contributions).",
    ),
    mock: bool = typer.Option(False, "--mock", help="Force MockOSBackend."),
) -> None:
    """Opt-in anonymous dataset recording (saves locally as .zip, never uploads automatically)."""
    norm_kind = kind.strip().lower()
    if norm_kind not in ("all", "gaze", "gestures"):
        raise typer.BadParameter("Kind must be 'all', 'gaze', or 'gestures'.")

    include_gaze = norm_kind in ("all", "gaze")
    include_gestures = norm_kind in ("all", "gestures")

    consent_text = build_consent_text(include_gaze=include_gaze, include_gestures=include_gestures)
    console.print(Panel(consent_text, title="Vision Contributor Consent", border_style="cyan"))

    ack = typer.prompt('Type "I AGREE" to confirm voluntary local recording (anything else cancels)', default="")
    if ack.strip().upper() != "I AGREE":
        console.print("[yellow]Contribution cancelled (consent not given). Nothing was recorded.[/yellow]")
        raise typer.Exit(1)

    cfg = VisionConfig()
    backend = create_os_backend(dry_run=True, force_mock=mock)
    monitor = backend.get_primary_monitor()

    resolved_mount = camera_mount or typer.prompt(
        f"Camera mount ({'/'.join(VALID_CAMERA_MOUNTS)})",
        default="top_center",
    )
    resolved_diag = float(
        screen_diagonal
        if screen_diagonal is not None
        else typer.prompt("Monitor diagonal (inches)", default=24.0, type=float)
    )
    resolved_glasses = glasses or typer.prompt(
        f"Glasses ({'/'.join(VALID_GLASSES)})",
        default="none",
    )
    resolved_lighting = lighting or typer.prompt(
        f"Room lighting ({'/'.join(VALID_LIGHTING)})",
        default="indoor_bright",
    )

    subject_id = generate_subject_id()
    meta = ContributorMetadata(
        subject_id=subject_id,
        consent_version=CONSENT_VERSION,
        consent_accepted_utc=utc_now_iso(),
        camera_mount=resolved_mount.strip(),
        screen_diagonal_inch=resolved_diag,
        screen_width=monitor.logical_width,
        screen_height=monitor.logical_height,
        glasses=resolved_glasses.strip(),
        lighting=resolved_lighting.strip(),
    )
    try:
        meta.validate()
    except ValueError as exc:
        console.print(f"[red]Invalid setup metadata: {exc}[/red]")
        raise typer.Exit(1) from exc

    base_out = output_dir if output_dir is not None else (cfg.data_dir / "contributions")
    contrib_dir = base_out / subject_id

    face_p, hand_p = ensure_mediapipe_models(cfg.models_dir)
    estimator = GazeEstimator(cfg.gazenet_onnx_path)
    cap, cam_idx, cam_name = _resolve_and_open_camera(camera, cfg)
    tracker = MediaPipeTracker(face_p, hand_p)
    extra_fields = meta.to_npz_fields()

    gaze_out: Path | None = None
    gestures_out: Path | None = None
    try:
        console.print(
            f"[cyan]Contributor ID: [bold]{subject_id}[/bold] | Camera /dev/video{cam_idx} ({cam_name})[/cyan]"
        )
        if include_gaze:
            gaze_out = collect_personal_gaze_dataset(
                cap=cap,
                tracker=tracker,
                gaze_estimator=estimator,
                monitor=monitor,
                config=cfg,
                backend=backend,
                pursuit_seconds=pursuit_seconds,
                sessions=sessions,
                append=False,
                head_sweep=head_sweep,
                head_sweep_seconds=head_sweep_seconds,
                out_path=contrib_dir / "gaze.npz",
                extra_fields=extra_fields,
            )
        if include_gestures:
            gestures_out = collect_personal_gestures_dataset(
                cap=cap,
                tracker=tracker,
                config=cfg,
                out_path=contrib_dir / "gestures.npz",
                extra_fields=extra_fields,
            )
    finally:
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()

    if gaze_out is None and gestures_out is None:
        console.print("[yellow]Recording cancelled before any dataset was saved.[/yellow]")
        raise typer.Exit(1)

    _, zip_path = package_contribution_bundle(
        contrib_dir=contrib_dir,
        metadata=meta,
        gaze_path=gaze_out,
        gestures_path=gestures_out,
    )
    summary = validate_contribution_bundle(zip_path)
    size_mb = zip_path.stat().st_size / 1e6
    console.print(
        f"[green]Contribution bundle saved locally:[/green] {zip_path} ({size_mb:.2f} MB)\n"
        f"  Subject ID: {summary['subject_id']} (consent v{summary['consent_version']})\n"
        f"  Gaze samples: {summary['gaze_samples']:,} | Gesture samples: {summary['gesture_samples']:,}\n"
        "  [dim]Nothing was uploaded automatically. Run 'uv run vision inspect-contrib' to verify or delete anytime.[/dim]"
    )


@app.command("inspect-contrib")
def inspect_contrib_cmd(
    bundle_path: Path = typer.Argument(..., help="Path to vision_contrib_<id>.zip bundle."),
) -> None:
    """Validate and inspect a contributor dataset .zip bundle."""
    try:
        summary = validate_contribution_bundle(bundle_path)
    except ValueError as exc:
        console.print(f"[red]Invalid bundle: {exc}[/red]")
        raise typer.Exit(1) from exc

    table = Table(title=f"Contribution Bundle: {bundle_path.name}")
    table.add_column("Field", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("Validation Status", "OK")
    table.add_row("Subject ID", str(summary["subject_id"]))
    table.add_row("Consent Version", str(summary["consent_version"]))
    table.add_row("Camera Mount", str(summary["camera_mount"]))
    table.add_row(
        "Screen",
        f"{summary['screen_diagonal_inch']:.1f}\" ({summary['screen_width']}x{summary['screen_height']})",
    )
    table.add_row("Glasses", str(summary["glasses"]))
    table.add_row("Lighting", str(summary["lighting"]))
    table.add_row("Gaze Samples", f"{summary['gaze_samples']:,}")
    table.add_row("Gesture Samples", f"{summary['gesture_samples']:,}")
    console.print(table)


if __name__ == "__main__":
    app()
