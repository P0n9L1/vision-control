"""Interactive fullscreen calibration, gaze sandbox, and live desktop HUD preview."""

from __future__ import annotations

import math
import time

import cv2
import numpy as np

from vision.bindings import ActionId, GestureBindings
from vision.config import VisionConfig
from vision.controller import ControlState, clamp_window_to_monitor
from vision.filters import ScreenGazeFilter
from vision.os_backend.base import MonitorInfo, OSBackend, WindowInfo
from vision.perception.calibration import (
    CalibrationMetrics,
    GazeCalibrator,
    generate_calibration_grid,
)
from vision.perception.gaze_model import (
    GazeEstimator,
    PersonalGazeEstimator,
    build_calibration_features,
)
from vision.perception.gesture_engine import GestureEngine, GestureEventType
from vision.perception.tracker import FaceObservation, HandObservation, MediaPipeTracker
from vision.snapping import WindowSnapper
from vision.window_zones import (
    WindowZoneBinder,
    WindowZoneUpdate,
    build_demo_window_layouts,
    filter_external_windows,
    sort_windows_active_first,
)
from vision.zones import (
    PersonalSessionCalibrator,
    SessionCalibrationMetrics,
    ZoneGazeClassifier,
    ZoneGrid,
    ZoneUpdate,
    generate_session_anchor_grid,
    next_grid_preset,
    parse_grid_spec,
)


CALIBRATION_WINDOW_TITLE = "Vision Calibration (Look at the dot, ESC to cancel)"
HUD_WINDOW_TITLE = "Vision OS Control (q=quit, c=calibrate, p=pause, t=trace)"
TEST_GAZE_WINDOW_TITLE = "Vision Gaze Sandbox (q=quit, c=recalibrate, r=reset)"


def _make_window_fullscreen(
    win_name: str,
    canvas: np.ndarray,
    backend: OSBackend | None = None,
) -> None:
    """Create OpenCV window and reliably promote it to true fullscreen on Hyprland/XWayland."""
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.imshow(win_name, canvas)
    cv2.waitKey(30)
    cv2.setWindowProperty(win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    cv2.waitKey(30)
    if backend is not None:
        backend.ensure_fullscreen_by_title(win_name)
        cv2.waitKey(60)


def _draw_corner_brackets(canvas: np.ndarray, w: int, h: int, arm: int = 28) -> None:
    color = (60, 72, 95)
    for cx, cy, dx, dy in (
        (6, 6, 1, 1),
        (w - 7, 6, -1, 1),
        (6, h - 7, 1, -1),
        (w - 7, h - 7, -1, -1),
    ):
        cv2.line(canvas, (cx, cy), (cx + dx * arm, cy), color, 2, cv2.LINE_AA)
        cv2.line(canvas, (cx, cy), (cx, cy + dy * arm), color, 2, cv2.LINE_AA)


def run_interactive_calibration(
    cap: cv2.VideoCapture,
    tracker: MediaPipeTracker,
    gaze_estimator: GazeEstimator,
    monitor: MonitorInfo,
    config: VisionConfig,
    samples_per_point: int = 20,
    settle_seconds: float = 0.55,
    backend: OSBackend | None = None,
) -> tuple[GazeCalibrator, CalibrationMetrics] | None:
    """Run a fullscreen 13-point personal gaze calibration and return fitted calibrator."""
    win_name = CALIBRATION_WINDOW_TITLE
    w, h = monitor.logical_width, monitor.logical_height
    points = generate_calibration_grid(w, h, margin_ratio=0.07)

    blank = np.full((h, w, 3), (18, 20, 26), dtype=np.uint8)
    _draw_corner_brackets(blank, w, h)
    _make_window_fullscreen(win_name, blank, backend=backend)

    all_features: list[np.ndarray] = []
    all_targets: list[tuple[float, float]] = []
    all_point_ids: list[int] = []

    try:
        for idx, (tx, ty) in enumerate(points):
            collected = 0
            point_start = time.monotonic()

            while collected < samples_per_point:
                ok, frame = cap.read()
                if not ok:
                    continue
                if config.mirror_camera:
                    frame = cv2.flip(frame, 1)

                now = time.monotonic()
                face, _ = tracker.process(frame, now)

                elapsed = now - point_start
                ready = elapsed >= settle_seconds

                if ready and face is not None and not face.is_blinking:
                    pred = gaze_estimator.predict(face)
                    feat = build_calibration_features(face, pred)
                    all_features.append(feat)
                    all_targets.append((float(tx), float(ty)))
                    all_point_ids.append(idx)
                    collected += 1

                canvas = np.full((h, w, 3), (18, 20, 26), dtype=np.uint8)
                _draw_corner_brackets(canvas, w, h)
                progress = collected / float(samples_per_point)

                pulse = int(24 + 6 * math.sin(now * 8.0))
                ring_color = (70, 220, 255) if face is not None else (60, 80, 240)
                cv2.circle(canvas, (tx, ty), pulse, (45, 52, 68), 2, cv2.LINE_AA)
                if progress > 0:
                    cv2.ellipse(
                        canvas,
                        (tx, ty),
                        (26, 26),
                        -90,
                        0,
                        int(360 * progress),
                        (80, 245, 160),
                        4,
                        cv2.LINE_AA,
                    )
                cv2.circle(canvas, (tx, ty), 8, ring_color, -1, cv2.LINE_AA)
                cv2.circle(canvas, (tx, ty), 3, (255, 255, 255), -1, cv2.LINE_AA)

                status = (
                    f"Point {idx + 1}/{len(points)} | Look at the dot naturally (slight head turn is OK!) | "
                    + (f"Face locked ({gaze_estimator.feature_mode})" if face is not None else "NO FACE - look at camera")
                )
                cv2.putText(
                    canvas,
                    status,
                    (40, h - 42),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.72,
                    (195, 205, 220),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow(win_name, canvas)
                key = cv2.waitKey(1) & 0xFF
                if key == 27 or key == ord("q"):
                    return None
    finally:
        cv2.destroyWindow(win_name)

    calibrator = GazeCalibrator(
        screen_width=w,
        screen_height=h,
        feature_mode=gaze_estimator.feature_mode,
    )
    metrics = calibrator.fit(
        np.asarray(all_features, dtype=np.float64),
        np.asarray(all_targets, dtype=np.float64),
        point_ids=np.asarray(all_point_ids, dtype=np.int32),
    )
    return calibrator, metrics


def run_personal_session_calibration(
    cap: cv2.VideoCapture,
    tracker: MediaPipeTracker,
    gaze_estimator: GazeEstimator,
    personal_estimator: PersonalGazeEstimator,
    monitor: MonitorInfo,
    config: VisionConfig,
    samples_per_point: int = 16,
    settle_seconds: float = 0.80,
    backend: OSBackend | None = None,
) -> tuple[PersonalSessionCalibrator, SessionCalibrationMetrics] | None:
    """Run a fast (~14s) 9-point edge-anchored session calibration over PersonalGazeNet."""
    win_name = CALIBRATION_WINDOW_TITLE
    w, h = monitor.logical_width, monitor.logical_height
    points = generate_session_anchor_grid(w, h)

    blank = np.full((h, w, 3), (18, 20, 26), dtype=np.uint8)
    _draw_corner_brackets(blank, w, h)
    _make_window_fullscreen(win_name, blank, backend=backend)

    raw_norms: list[tuple[float, float]] = []
    target_norms: list[tuple[float, float]] = []
    point_ids: list[int] = []

    try:
        for idx, (tx, ty) in enumerate(points):
            collected = 0
            point_start = time.monotonic()

            while collected < samples_per_point:
                ok, frame = cap.read()
                if not ok:
                    continue
                if config.mirror_camera:
                    frame = cv2.flip(frame, 1)

                now = time.monotonic()
                face, _ = tracker.process(frame, now)
                elapsed = now - point_start
                ready = elapsed >= settle_seconds

                if ready and face is not None and not face.is_blinking:
                    pred = gaze_estimator.predict(face)
                    sx, sy = personal_estimator.predict_screen_xy(face, pred, w, h)
                    raw_norms.append((sx / float(w), sy / float(h)))
                    target_norms.append((tx / float(w), ty / float(h)))
                    point_ids.append(idx)
                    collected += 1

                canvas = np.full((h, w, 3), (18, 20, 26), dtype=np.uint8)
                _draw_corner_brackets(canvas, w, h)
                progress = collected / float(samples_per_point)

                pulse = int(22 + 5 * math.sin(now * 8.0))
                if face is None:
                    ring_color = (60, 80, 240)
                    phase_msg = "NO FACE - look at camera"
                elif not ready:
                    ring_color = (40, 180, 255)
                    settle_prog = min(1.0, elapsed / max(settle_seconds, 1e-3))
                    cv2.ellipse(
                        canvas,
                        (tx, ty),
                        (26, 26),
                        -90,
                        0,
                        int(360 * settle_prog),
                        (40, 180, 255),
                        3,
                        cv2.LINE_AA,
                    )
                    phase_msg = "Look here..."
                else:
                    ring_color = (80, 245, 160)
                    phase_msg = f"Hold steady... ({collected}/{samples_per_point})"

                cv2.circle(canvas, (tx, ty), pulse, (45, 52, 68), 2, cv2.LINE_AA)
                if progress > 0:
                    cv2.ellipse(
                        canvas,
                        (tx, ty),
                        (24, 24),
                        -90,
                        0,
                        int(360 * progress),
                        (80, 245, 160),
                        4,
                        cv2.LINE_AA,
                    )
                cv2.circle(canvas, (tx, ty), 8, ring_color, -1, cv2.LINE_AA)
                cv2.circle(canvas, (tx, ty), 3, (255, 255, 255), -1, cv2.LINE_AA)

                status = f"Session Calibration {idx + 1}/{len(points)} | {phase_msg}"
                cv2.putText(
                    canvas,
                    status,
                    (40, h - 42),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.72,
                    (195, 205, 220),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow(win_name, canvas)
                key = cv2.waitKey(1) & 0xFF
                if key == 27 or key == ord("q"):
                    return None
    finally:
        cv2.destroyWindow(win_name)

    calibrator = PersonalSessionCalibrator(screen_width=w, screen_height=h)
    metrics = calibrator.fit(
        np.asarray(raw_norms, dtype=np.float64),
        np.asarray(target_norms, dtype=np.float64),
        point_ids=np.asarray(point_ids, dtype=np.int32),
    )
    return calibrator, metrics


def _make_zone_state(
    width: int,
    height: int,
    cols: int,
    rows: int,
    config: VisionConfig,
    session_calibrator: PersonalSessionCalibrator | None,
) -> tuple[ZoneGrid, list[WindowInfo], ZoneGazeClassifier]:
    grid = ZoneGrid(width, height, cols=cols, rows=rows, pad_x=36, pad_y=64, gap=6)
    tiles = [z.to_window_info() for z in grid.zones]
    sx = session_calibrator.sigma_x_norm if session_calibrator is not None else None
    sy = session_calibrator.sigma_y_norm if session_calibrator is not None else None
    clf = ZoneGazeClassifier(
        grid=grid,
        sigma_x_norm=sx,
        sigma_y_norm=sy,
        switch_dwell_ms=config.zone_switch_dwell_ms,
    )
    return grid, tiles, clf


def _make_window_bind_grid(width: int, height: int, cols: int, rows: int) -> ZoneGrid:
    """Full-screen zero-padding grid aligned with desktop window coordinates."""
    return ZoneGrid(width, height, cols=cols, rows=rows, pad_x=0, pad_y=0, gap=0)


def _poll_local_windows(backend: OSBackend | None, monitor: MonitorInfo) -> list[WindowInfo]:
    """Fetch external OS windows translated into monitor-local coordinates."""
    if backend is None:
        return []
    raw = filter_external_windows(backend.get_windows())
    local: list[WindowInfo] = []
    for win in raw:
        if win.monitor_id not in (monitor.id, 0) and (
            win.right <= monitor.x or win.x >= monitor.x + monitor.logical_width
        ):
            continue
        local.append(
            WindowInfo(
                address=win.address,
                title=win.title,
                app_class=win.app_class,
                x=win.x - monitor.x,
                y=win.y - monitor.y,
                width=win.width,
                height=win.height,
                workspace_id=win.workspace_id,
                focused=win.focused,
                floating=win.floating,
                mapped=win.mapped,
                monitor_id=win.monitor_id,
                focus_history_id=win.focus_history_id,
            )
        )
    return local


def run_fullscreen_gaze_test(
    cap: cv2.VideoCapture,
    tracker: MediaPipeTracker,
    gaze_estimator: GazeEstimator,
    calibrator: GazeCalibrator | None,
    gaze_filter: ScreenGazeFilter,
    gesture_engine: GestureEngine,
    monitor: MonitorInfo,
    config: VisionConfig,
    backend: OSBackend | None = None,
    personal_estimator: PersonalGazeEstimator | None = None,
    grid_spec: str = "6x4",
    mode: str = "zones",
    session_calibrator: PersonalSessionCalibrator | None = None,
    window_bind: bool = False,
    bindings: GestureBindings | None = None,
) -> GazeCalibrator | None:
    """Fullscreen static-zone, window-bound grid & cursor sandbox."""
    win_name = TEST_GAZE_WINDOW_TITLE
    w, h = monitor.logical_width, monitor.logical_height
    cols, rows = parse_grid_spec(grid_spec)
    cur_mode = "zones" if mode == "zones" else "cursor"
    use_session_cal = session_calibrator is not None
    use_window_bind = bool(window_bind)
    active_bindings = bindings or GestureBindings.load_or_default(config.gesture_bindings_path)
    local_mon = MonitorInfo(id=monitor.id, name=monitor.name, x=0, y=0, width=w, height=h, scale=1.0)

    active_cal = session_calibrator if use_session_cal else None
    zone_grid, tiles, zone_clf = _make_zone_state(w, h, cols, rows, config, active_cal)
    bind_grid = _make_window_bind_grid(w, h, cols, rows)
    win_binder = WindowZoneBinder(
        grid=bind_grid,
        monitor_x=0,
        monitor_y=0,
        switch_dwell_ms=config.zone_switch_dwell_ms,
    )
    demo_layouts = build_demo_window_layouts(w, h, 0, 0)
    real_windows = _poll_local_windows(backend, monitor) if use_window_bind else []
    layout_idx = 0
    last_win_poll = time.monotonic()

    hidden_tiles: set[str] = set()
    active_tile: str | None = None
    win_overrides: dict[str, tuple[int, int, int, int, bool]] = {}
    win_orig_rects: dict[str, tuple[int, int, int, int, bool]] = {}
    drag_addr: str | None = None
    drag_pos: tuple[float, float] = (0.0, 0.0)
    scroll_counters: dict[str, int] = {}
    sandbox_scroll_accum: float = 0.0
    sandbox_paused: bool = False
    snapper = WindowSnapper(snap_margin_px=config.snap_margin_px, hysteresis_ms=config.snap_hysteresis_ms)
    last_action = (
        f"Mode={cur_mode.upper()} {cols}x{rows} ({'WIN-BIND' if use_window_bind else f'{zone_grid.count} zones'}) | "
        "Pinch=Select, PinchHold+Move=Drag, V-Move=Scroll, PalmSwipes=Min/Snap"
    )

    init_canvas = np.full((h, w, 3), (16, 18, 25), dtype=np.uint8)
    _make_window_fullscreen(win_name, init_canvas, backend=backend)

    last_raw_xy: tuple[float, float] | None = None
    last_gaze_xy: tuple[float, float] | None = None
    last_zone_update: ZoneUpdate | None = None
    last_win_zone: WindowZoneUpdate | None = None
    prev_t = time.monotonic()
    fps = 30.0

    def _current_layout_source() -> tuple[str, list[WindowInfo], bool]:
        nonlocal layout_idx
        sources: list[tuple[str, list[WindowInfo], bool]] = []
        if real_windows:
            sources.append(("Live Hyprland", real_windows, True))
        for name, wlist in demo_layouts:
            sources.append((name, wlist, False))
        layout_idx %= len(sources)
        return sources[layout_idx]

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            if config.mirror_camera:
                frame = cv2.flip(frame, 1)

            now = time.monotonic()
            dt = max(now - prev_t, 1e-4)
            fps = 0.9 * fps + 0.1 * (1.0 / dt)
            prev_t = now

            if use_window_bind and backend is not None and (now - last_win_poll >= 0.25):
                real_windows = _poll_local_windows(backend, monitor)
                last_win_poll = now

            face, hand = tracker.process(frame, now)
            if face is not None and not face.is_blinking:
                pred = gaze_estimator.predict(face)
                if personal_estimator is not None:
                    raw_x, raw_y = personal_estimator.predict_screen_xy(face, pred, w, h)
                    if session_calibrator is not None and use_session_cal:
                        raw_x, raw_y = session_calibrator.predict_px(raw_x, raw_y, w, h)
                elif calibrator is not None:
                    feat = build_calibration_features(face, pred)
                    raw_x, raw_y = calibrator.predict(feat)
                else:
                    raw_x, raw_y = w * 0.5, h * 0.5

                last_raw_xy = (raw_x, raw_y)
                if cur_mode == "zones":
                    last_zone_update = zone_clf.update(raw_x, raw_y, now)
                    last_gaze_xy = (last_zone_update.zone.cx, last_zone_update.zone.cy)
                else:
                    last_gaze_xy = gaze_filter(raw_x, raw_y, now)

            target: WindowInfo | None = None
            layout_name = "Grid"
            visible_wins: list[WindowInfo] = []

            def _apply_active_order(src_list: list[WindowInfo]) -> list[WindowInfo]:
                vis: list[WindowInfo] = []
                for win in src_list:
                    if win.address in hidden_tiles:
                        continue
                    ov = win_overrides.get(win.address)
                    if ov is not None:
                        win = WindowInfo(
                            address=win.address,
                            title=win.title,
                            app_class=win.app_class,
                            x=ov[0],
                            y=ov[1],
                            width=ov[2],
                            height=ov[3],
                            workspace_id=win.workspace_id,
                            focused=win.focused,
                            floating=ov[4],
                            mapped=win.mapped,
                            monitor_id=win.monitor_id,
                            focus_history_id=win.focus_history_id,
                        )
                    vis.append(win)
                if active_tile is not None and any(win.address == active_tile for win in vis):
                    vis = [
                        WindowInfo(**{**win.__dict__, "focused": (win.address == active_tile)})
                        for win in vis
                    ]
                return sort_windows_active_first(vis)

            def _refresh_window_bind(src_list: list[WindowInfo]) -> tuple[list[WindowInfo], WindowInfo | None]:
                nonlocal last_win_zone, last_gaze_xy
                ordered_wins = _apply_active_order(src_list)
                tgt: WindowInfo | None = None
                if last_zone_update is not None:
                    last_win_zone = win_binder.update(
                        last_zone_update.probabilities,
                        last_zone_update.calibrated_x,
                        last_zone_update.calibrated_y,
                        ordered_wins,
                        now,
                    )
                    tgt = last_win_zone.window
                    if tgt is not None:
                        pad_x = min(8.0, max(0.0, tgt.width * 0.25))
                        pad_y = min(8.0, max(0.0, tgt.height * 0.25))
                        last_gaze_xy = (
                            min(max(last_zone_update.zone.cx, float(tgt.x + pad_x)), float(tgt.right - pad_x)),
                            min(max(last_zone_update.zone.cy, float(tgt.y + pad_y)), float(tgt.bottom - pad_y)),
                        )
                return ordered_wins, tgt

            if cur_mode == "zones" and use_window_bind:
                layout_name, src_wins, _ = _current_layout_source()
                visible_wins, target = _refresh_window_bind(src_wins)
            else:
                last_win_zone = None
                visible_tiles = [t for t in tiles if t.address not in hidden_tiles]
                visible_by_addr = {t.address: t for t in visible_tiles}
                if cur_mode == "zones":
                    if last_zone_update is not None:
                        target = visible_by_addr.get(f"zone_{last_zone_update.zone.zone_id}")
                else:
                    snap = (
                        snapper.update(last_gaze_xy[0], last_gaze_xy[1], visible_tiles, now)
                        if last_gaze_xy is not None
                        else None
                    )
                    target = snap.window if snap is not None else None

            gesture = gesture_engine.update(hand, now)
            action = active_bindings.get_action(gesture.gesture_id)
            target_label = (target.app_class or target.title) if target is not None else ""

            if action == ActionId.TOGGLE_PAUSE and gesture.event != GestureEventType.NONE:
                sandbox_paused = not sandbox_paused
                drag_addr = None
                last_action = "PAUSED" if sandbox_paused else "RESUMED"
            elif not sandbox_paused:
                needs_refresh = False
                ev = gesture.event
                if action == ActionId.MOVE_WINDOW and use_window_bind:
                    if ev == GestureEventType.PINCH_DRAG_START and target is not None:
                        drag_addr = target.address
                        active_tile = target.address
                        drag_pos = (float(target.x), float(target.y))
                        last_action = f"Grabbed: {target_label} (move hand to drag)"
                        needs_refresh = True
                    elif ev == GestureEventType.PINCH_DRAG_MOVE and drag_addr is not None:
                        dwin = next((item for item in visible_wins if item.address == drag_addr), None)
                        if dwin is not None:
                            raw_nx = drag_pos[0] + gesture.drag_dx * w * config.drag_gain_x
                            raw_ny = drag_pos[1] + gesture.drag_dy * h * config.drag_gain_y
                            nx, ny = clamp_window_to_monitor(raw_nx, raw_ny, dwin.width, dwin.height, local_mon)
                            drag_pos = (nx, ny)
                            win_overrides[drag_addr] = (
                                int(round(nx)),
                                int(round(ny)),
                                dwin.width,
                                dwin.height,
                                True,
                            )
                            last_action = f"Moving {dwin.app_class or dwin.title} -> ({int(round(nx))}, {int(round(ny))})"
                            needs_refresh = True
                    elif ev == GestureEventType.PINCH_DRAG_END and drag_addr is not None:
                        last_action = f"Dropped: {drag_addr}"
                        drag_addr = None
                elif action == ActionId.SCROLL:
                    s_delta = gesture.scroll_delta
                    if s_delta == 0 and ev == GestureEventType.PINCH_DRAG_MOVE:
                        sandbox_scroll_accum += -gesture.drag_dy * config.scroll_sensitivity
                        s_delta = int(sandbox_scroll_accum)
                        sandbox_scroll_accum -= s_delta
                    elif ev == GestureEventType.PINCH_DRAG_END:
                        sandbox_scroll_accum = 0.0
                    if s_delta != 0:
                        skey = target.address if target is not None else "desktop"
                        scroll_counters[skey] = scroll_counters.get(skey, 0) + s_delta
                        last_action = f"Scroll {target_label or 'Desktop'}: {scroll_counters[skey]:+d} ({s_delta:+d})"
                elif action in (ActionId.FOCUS_OR_CLICK, ActionId.DOUBLE_CLICK) and ev in (
                    GestureEventType.PINCH_CLICK,
                    GestureEventType.DOUBLE_PINCH,
                ):
                    if target is not None:
                        active_tile = target.address
                        verb = "Double-Click" if action == ActionId.DOUBLE_CLICK else "Selected"
                        last_action = f"{verb}: {target_label}"
                        needs_refresh = True
                elif action == ActionId.MINIMIZE_OR_RESTORE and ev != GestureEventType.NONE:
                    if target is not None:
                        hidden_tiles.add(target.address)
                        last_action = f"Minimized: {target_label} (press r to restore)"
                        needs_refresh = True
                    elif hidden_tiles:
                        hidden_tiles.clear()
                        last_action = "Restored all"
                        needs_refresh = True
                elif action == ActionId.CLOSE_WINDOW and target is not None and ev != GestureEventType.NONE:
                    hidden_tiles.add(target.address)
                    last_action = f"Closed: {target_label} (press r to restore)"
                    needs_refresh = True
                elif action in (ActionId.SNAP_LEFT, ActionId.SNAP_RIGHT) and target is not None and use_window_bind and ev != GestureEventType.NONE:
                    sgap, stop, sbot = 12, 54, 44
                    shw = (w - 3 * sgap) // 2
                    shh = max(120, h - stop - sbot)
                    stx = sgap if action == ActionId.SNAP_LEFT else 2 * sgap + shw
                    win_overrides[target.address] = (stx, stop, shw, shh, True)
                    active_tile = target.address
                    last_action = f"Snap {'Left' if action == ActionId.SNAP_LEFT else 'Right'}: {target_label}"
                    needs_refresh = True
                elif action == ActionId.TOGGLE_MAXIMIZE and target is not None and use_window_bind and ev != GestureEventType.NONE:
                    if target.address in win_orig_rects:
                        win_overrides[target.address] = win_orig_rects.pop(target.address)
                        last_action = f"Restored size: {target_label}"
                    else:
                        win_orig_rects[target.address] = (target.x, target.y, target.width, target.height, target.floating)
                        win_overrides[target.address] = (12, 54, max(200, w - 24), max(120, h - 98), True)
                        last_action = f"Maximized: {target_label}"
                    active_tile = target.address
                    needs_refresh = True

                if needs_refresh and cur_mode == "zones" and use_window_bind:
                    _, src_wins_ref, _ = _current_layout_source()
                    visible_wins, target = _refresh_window_bind(src_wins_ref)

            canvas = np.full((h, w, 3), (16, 18, 25), dtype=np.uint8)
            _draw_corner_brackets(canvas, w, h)

            if cur_mode == "zones" and use_window_bind:
                layout_obj = last_win_zone.layout if last_win_zone is not None else win_binder.build_layout(visible_wins)
                probs = last_win_zone.zone_probs if last_win_zone is not None else (
                    last_zone_update.probabilities if last_zone_update is not None else None
                )
                locked_addr = target.address if target is not None else None
                pending_addr = last_win_zone.pending_address if last_win_zone is not None else None

                # 1. Subtle 6x4 background cells showing dynamic cell ownership + probability heat
                for idx_c, bcell in enumerate(bind_grid.zones):
                    owner = layout_obj.cell_owner[idx_c] if idx_c < len(layout_obj.cell_owner) else None
                    prob = float(probs[idx_c]) if (probs is not None and idx_c < len(probs)) else 0.0
                    heat = min(1.0, max(0.0, (prob - 0.04) * 3.0)) if prob >= 0.06 else 0.0
                    if owner is not None and owner == locked_addr:
                        cfill = (int(34 + 28 * heat), int(62 + 32 * heat), int(88 + 38 * heat))
                    elif owner is not None and owner == active_tile:
                        cfill = (int(28 + 22 * heat), int(54 + 26 * heat), int(44 + 22 * heat))
                    elif owner is not None:
                        cfill = (int(22 + 24 * heat), int(26 + 30 * heat), int(38 + 42 * heat))
                    else:
                        cfill = (int(16 + 18 * heat), int(18 + 20 * heat), int(25 + 24 * heat))
                    cv2.rectangle(canvas, (bcell.x, bcell.y), (bcell.right, bcell.bottom), cfill, -1)
                    cv2.rectangle(canvas, (bcell.x, bcell.y), (bcell.right, bcell.bottom), (42, 48, 64), 1)

                # 2. Desktop windows bottom-to-top (active/focused window last so it covers inactive ones)
                for win in reversed(visible_wins):
                    is_dragging = win.address == drag_addr
                    is_looked = win.address == locked_addr
                    is_pending = win.address == pending_addr and (last_win_zone is not None and last_win_zone.is_switching)
                    is_active = win.address == active_tile or win.focused
                    score = last_win_zone.window_scores.get(win.address, 0.0) if last_win_zone is not None else 0.0
                    owned_cells = layout_obj.window_cells.get(win.address, ())
                    n_cells = len(owned_cells)

                    if is_dragging:
                        w_border, w_thick = (60, 215, 255), 3
                    elif is_looked:
                        w_border, w_thick = (90, 240, 255), 3
                    elif is_pending:
                        w_border, w_thick = (120, 200, 255), 2
                    elif is_active:
                        w_border, w_thick = (110, 235, 155), 2
                    else:
                        w_border, w_thick = (95, 108, 134), 1

                    x1 = max(0, min(w - 1, win.x))
                    y1 = max(0, min(h - 1, win.y))
                    x2 = max(x1 + 2, min(w - 1, win.right))
                    y2 = max(y1 + 2, min(h - 1, win.bottom))

                    # Active, dragged, or floating windows sit above underlying windows and re-tint their bound grid blocks
                    if win.floating or win.focused or is_dragging:
                        base_rgb = (40, 56, 74) if is_dragging else ((24, 34, 46) if is_looked else ((22, 36, 32) if is_active else (24, 28, 40)))
                        cv2.rectangle(canvas, (x1, y1), (x2, y2), base_rgb, -1)
                        for idx_c in owned_cells:
                            if idx_c >= len(bind_grid.zones):
                                continue
                            bcell = bind_grid.zones[idx_c]
                            cx1, cy1 = max(x1, bcell.x), max(y1, bcell.y)
                            cx2, cy2 = min(x2, bcell.right), min(y2, bcell.bottom)
                            if cx2 <= cx1 or cy2 <= cy1:
                                continue
                            prob = float(probs[idx_c]) if (probs is not None and idx_c < len(probs)) else 0.0
                            heat = min(1.0, max(0.0, (prob - 0.04) * 3.0)) if prob >= 0.06 else 0.0
                            if is_dragging:
                                cfill = (int(44 + 24 * heat), int(78 + 26 * heat), int(96 + 30 * heat))
                            elif is_looked:
                                cfill = (int(34 + 28 * heat), int(62 + 32 * heat), int(88 + 38 * heat))
                            elif is_active:
                                cfill = (int(28 + 22 * heat), int(54 + 26 * heat), int(44 + 22 * heat))
                            else:
                                cfill = (int(22 + 24 * heat), int(26 + 30 * heat), int(38 + 42 * heat))
                            cv2.rectangle(canvas, (cx1, cy1), (cx2, cy2), cfill, -1)
                            cv2.rectangle(canvas, (cx1, cy1), (cx2, cy2), (48, 56, 74), 1)
                    cv2.rectangle(canvas, (x1, y1), (x2, y2), w_border, w_thick)

                    if is_pending and last_win_zone is not None:
                        bar_w = max(2, int((x2 - x1) * last_win_zone.switch_progress))
                        cv2.rectangle(canvas, (x1, y1), (x1 + bar_w, min(y2, y1 + 6)), (120, 220, 255), -1)

                    sc_val = scroll_counters.get(win.address, 0)
                    sc_txt = f" | Scroll:{sc_val:+d}" if sc_val != 0 else ""
                    wlabel = f"{(win.app_class or win.title)[:22]} | {n_cells} cells | {score*100:.0f}%{sc_txt}"
                    cv2.putText(
                        canvas,
                        wlabel,
                        (x1 + 14, min(y2 - 12, y1 + 34)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.72 if win.width >= 380 else 0.54,
                        (245, 250, 255) if (is_looked or is_dragging) else (195, 205, 225),
                        2 if win.width >= 380 else 1,
                        cv2.LINE_AA,
                    )
                    if is_dragging:
                        cv2.putText(
                            canvas,
                            "DRAGGING",
                            (x1 + 14, min(y2 - 10, y1 + 64)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (60, 215, 255),
                            2,
                            cv2.LINE_AA,
                        )
                    elif is_active:
                        cv2.putText(
                            canvas,
                            "ACTIVE",
                            (x1 + 14, min(y2 - 10, y1 + 64)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (110, 240, 160),
                            2,
                            cv2.LINE_AA,
                        )
            else:
                locked_addr = target.address if target is not None else None
                pending_addr = (
                    f"zone_{last_zone_update.pending_zone_id}"
                    if (cur_mode == "zones" and last_zone_update is not None and last_zone_update.pending_zone_id is not None)
                    else None
                )
                probs = last_zone_update.probabilities if (cur_mode == "zones" and last_zone_update is not None) else None

                for idx_t, tile in enumerate(tiles):
                    if tile.address in hidden_tiles:
                        continue
                    is_looked = tile.address == locked_addr
                    is_active = tile.address == active_tile
                    is_pending = tile.address == pending_addr
                    prob = float(probs[idx_t]) if (probs is not None and idx_t < len(probs)) else 0.0

                    if is_looked:
                        fill = (52, 86, 118)
                        border = (90, 240, 255)
                        b_thick = 3
                    elif is_active:
                        fill = (42, 66, 56)
                        border = (110, 235, 155)
                        b_thick = 2
                    else:
                        heat = min(1.0, max(0.0, (prob - 0.05) * 3.0)) if prob >= 0.08 else 0.0
                        fill = (int(26 + 24 * heat), int(30 + 36 * heat), int(42 + 48 * heat))
                        border = (95, 175, 210) if is_pending else (58, 66, 86)
                        b_thick = 2 if is_pending else 1

                    cv2.rectangle(canvas, (tile.x, tile.y), (tile.right, tile.bottom), fill, -1)
                    cv2.rectangle(canvas, (tile.x, tile.y), (tile.right, tile.bottom), border, b_thick)

                    font_scale = 0.85 if tile.width >= 260 else (0.62 if tile.width >= 150 else 0.50)
                    tx_pad = 12 if tile.width < 220 else 20
                    ty_pad = 28 if tile.height < 180 else 42
                    cv2.putText(
                        canvas,
                        tile.title,
                        (tile.x + tx_pad, tile.y + ty_pad),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        font_scale,
                        (240, 248, 255) if is_looked else (165, 175, 195),
                        2 if tile.width >= 200 else 1,
                        cv2.LINE_AA,
                    )
                    if is_active:
                        cv2.putText(
                            canvas,
                            "ACTIVE",
                            (tile.x + tx_pad, min(tile.bottom - 10, tile.y + ty_pad + 28)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.50,
                            (110, 240, 160),
                            1,
                            cv2.LINE_AA,
                        )

            # Reticle
            if last_gaze_xy is not None:
                gx, gy = int(last_gaze_xy[0]), int(last_gaze_xy[1])
                if cur_mode == "zones":
                    cv2.circle(canvas, (gx, gy), 18, (80, 235, 255), 2, cv2.LINE_AA)
                    cv2.circle(canvas, (gx, gy), 5, (255, 255, 255), -1, cv2.LINE_AA)
                    if (
                        not use_window_bind
                        and last_zone_update is not None
                        and last_zone_update.is_switching
                        and last_zone_update.pending_zone_id is not None
                    ):
                        pz = zone_grid.zones[last_zone_update.pending_zone_id]
                        cv2.ellipse(
                            canvas,
                            (int(pz.cx), int(pz.cy)),
                            (18, 18),
                            -90,
                            0,
                            int(360 * last_zone_update.switch_progress),
                            (120, 210, 255),
                            2,
                            cv2.LINE_AA,
                        )
                else:
                    cv2.circle(canvas, (gx, gy), 22, (70, 220, 255), 2, cv2.LINE_AA)
                    cv2.line(canvas, (gx - 12, gy), (gx + 12, gy), (70, 220, 255), 1, cv2.LINE_AA)
                    cv2.line(canvas, (gx, gy - 12), (gx, gy + 12), (70, 220, 255), 1, cv2.LINE_AA)
                    cv2.circle(canvas, (gx, gy), 5, (255, 255, 255), -1, cv2.LINE_AA)

                if gesture.close_progress > 0.02:
                    cv2.ellipse(
                        canvas,
                        (gx, gy),
                        (28, 28),
                        -90,
                        0,
                        int(360 * gesture.close_progress),
                        (50, 60, 255),
                        4,
                        cv2.LINE_AA,
                    )

            face_tag = (
                f"Head y:{math.degrees(face.head_yaw):+.0f} p:{math.degrees(face.head_pitch):+.0f} | "
                f"Iris x:{0.5*(face.iris_a_rx+face.iris_b_rx):+.2f} y:{0.5*(face.iris_a_ry+face.iris_b_ry):+.2f}"
                if face is not None
                else "NO FACE"
            )
            if cur_mode == "zones" and use_window_bind:
                wname = (target.app_class or target.title)[:18] if target is not None else "Desktop"
                wconf = (last_win_zone.confidence * 100.0) if last_win_zone is not None else 0.0
                zone_tag = f"WIN-BIND {zone_grid.spec} [{layout_name}] | Lock:{wname} ({wconf:.0f}%)"
            elif cur_mode == "zones" and last_zone_update is not None:
                zone_tag = (
                    f"ZONES {zone_grid.spec} ({zone_grid.count}) | "
                    f"Lock:#{last_zone_update.zone.label} ({last_zone_update.confidence*100:.0f}%)"
                )
            else:
                zone_tag = f"MODE:{cur_mode.upper()} {zone_grid.spec}"
            cal_tag = (
                "Cal:Edge"
                if (session_calibrator is not None and use_session_cal)
                else ("Cal:OFF(Base)" if session_calibrator is not None else "Cal:Base")
            )
            cv2.putText(
                canvas,
                f"FPS:{fps:.0f} | {zone_tag} | {cal_tag} | Gest:{gesture.label} | {face_tag}",
                (36, 38),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (170, 220, 250),
                2,
                cv2.LINE_AA,
            )
            hint_tail = "w=win-bind l=layout g=grid m=mode c=cal 0=cal r=reset q=quit" if use_window_bind else "w=win-bind g=grid m=mode c=cal 0=cal-on/off r=reset q=quit"
            cv2.putText(
                canvas,
                f"{last_action}   [{hint_tail}]",
                (36, h - 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (220, 228, 240),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow(win_name, canvas)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break
            elif key == ord("r"):
                hidden_tiles.clear()
                win_overrides.clear()
                win_orig_rects.clear()
                scroll_counters.clear()
                drag_addr = None
                sandbox_paused = False
                active_tile = None
                win_binder.reset()
                last_action = f"Reset ({layout_name if use_window_bind else f'{zone_grid.count} zones'})"
            elif key == ord("w"):
                use_window_bind = not use_window_bind
                hidden_tiles.clear()
                win_overrides.clear()
                win_orig_rects.clear()
                scroll_counters.clear()
                drag_addr = None
                active_tile = None
                win_binder.reset()
                snapper.reset()
                last_win_zone = None
                if use_window_bind and backend is not None:
                    real_windows = _poll_local_windows(backend, monitor)
                    last_win_poll = now
                last_action = f"Window-Bind {'ON' if use_window_bind else 'OFF'}"
            elif key == ord("l") and use_window_bind:
                layout_idx += 1
                hidden_tiles.clear()
                win_overrides.clear()
                win_orig_rects.clear()
                scroll_counters.clear()
                drag_addr = None
                active_tile = None
                win_binder.reset()
                last_win_zone = None
                lname_next, _, _ = _current_layout_source()
                last_action = f"Layout -> {lname_next}"
            elif key == ord("g"):
                cols, rows = next_grid_preset(cols, rows)
                active_cal = session_calibrator if use_session_cal else None
                zone_grid, tiles, zone_clf = _make_zone_state(w, h, cols, rows, config, active_cal)
                bind_grid = _make_window_bind_grid(w, h, cols, rows)
                win_binder = WindowZoneBinder(
                    grid=bind_grid,
                    monitor_x=0,
                    monitor_y=0,
                    switch_dwell_ms=config.zone_switch_dwell_ms,
                )
                hidden_tiles.clear()
                active_tile = None
                last_zone_update = None
                last_win_zone = None
                snapper.reset()
                if last_raw_xy is not None and cur_mode == "zones":
                    last_zone_update = zone_clf.update(last_raw_xy[0], last_raw_xy[1], now)
                last_action = f"Grid switched to {cols}x{rows} ({zone_grid.count} zones)"
            elif key == ord("m"):
                cur_mode = "cursor" if cur_mode == "zones" else "zones"
                zone_clf.reset()
                win_binder.reset()
                gaze_filter.reset()
                snapper.reset()
                last_zone_update = None
                last_win_zone = None
                last_action = f"Switched to {cur_mode.upper()} mode ({cols}x{rows})"
            elif key == ord("0"):
                use_session_cal = not use_session_cal
                active_cal = session_calibrator if use_session_cal else None
                zone_grid, tiles, zone_clf = _make_zone_state(w, h, cols, rows, config, active_cal)
                win_binder.reset()
                gaze_filter.reset()
                snapper.reset()
                last_zone_update = None
                last_win_zone = None
                if session_calibrator is None:
                    last_action = "No session calibration loaded (using Base PersonalGazeNet)"
                else:
                    last_action = f"Session calibration {'ON' if use_session_cal else 'OFF (using Base PersonalGazeNet)'}"
            elif key == ord("c"):
                cv2.destroyWindow(win_name)
                if personal_estimator is not None:
                    res_s = run_personal_session_calibration(
                        cap, tracker, gaze_estimator, personal_estimator, monitor, config, backend=backend
                    )
                    if res_s is not None:
                        session_calibrator, s_metrics = res_s
                        use_session_cal = True
                        session_calibrator.save(config.personal_session_calibration_path)
                        zone_grid, tiles, zone_clf = _make_zone_state(
                            w, h, cols, rows, config, session_calibrator
                        )
                        win_binder.reset()
                        gaze_filter.reset()
                        last_zone_update = None
                        last_win_zone = None
                        last_action = (
                            f"Cal OK: {s_metrics.mean_error_px:.1f}px "
                            f"Gain=({s_metrics.gain_x:.2f}x,{s_metrics.gain_y:.2f}x)"
                        )
                else:
                    res = run_interactive_calibration(cap, tracker, gaze_estimator, monitor, config, backend=backend)
                    if res is not None:
                        calibrator, metrics = res
                        calibrator.save(config.calibration_path)
                        zone_clf.reset()
                        win_binder.reset()
                        gaze_filter.reset()
                        last_zone_update = None
                        last_win_zone = None
                        last_action = (
                            f"Recalibrated: {metrics.mean_error_px:.1f}px "
                            f"(X:{metrics.mean_error_x_px:.1f}, Y:{metrics.mean_error_y_px:.1f})"
                        )
                _make_window_fullscreen(win_name, canvas, backend=backend)
    finally:
        cv2.destroyWindow(win_name)

    return calibrator


def render_hud_frame(
    bgr_frame: np.ndarray,
    face: FaceObservation | None,
    hand: HandObservation | None,
    state: ControlState,
    windows: list[WindowInfo],
    monitor: MonitorInfo,
    feature_mode: str,
    dry_run: bool,
    fps: float,
    trace_cursor: bool = False,
    window_zone_update: WindowZoneUpdate | None = None,
    zone_grid: ZoneGrid | None = None,
) -> np.ndarray:
    """Render side-by-side debug HUD: webcam + eye patches (left) and desktop map (right)."""
    cam = cv2.resize(bgr_frame, (480, 360))
    ch, cw = cam.shape[:2]

    # Overlay eye crops (36x60 scaled x2) in top-left corner of webcam panel
    if face is not None:
        ea = cv2.cvtColor(cv2.resize(face.eye_a_patch, (120, 72)), cv2.COLOR_GRAY2BGR)
        eb = cv2.cvtColor(cv2.resize(face.eye_b_patch, (120, 72)), cv2.COLOR_GRAY2BGR)
        cam[8:80, 8:128] = ea
        cam[8:80, 136:256] = eb
        cv2.rectangle(cam, (8, 8), (128, 80), (90, 220, 255), 1)
        cv2.rectangle(cam, (136, 8), (256, 80), (90, 220, 255), 1)
        ix = 0.5 * (face.iris_a_rx + face.iris_b_rx)
        iy = 0.5 * (face.iris_a_ry + face.iris_b_ry)
        hy_deg = math.degrees(face.head_yaw)
        hp_deg = math.degrees(face.head_pitch)
        cv2.putText(
            cam,
            f"Head y:{hy_deg:+.0f} p:{hp_deg:+.0f} | Iris x:{ix:+.2f} y:{iy:+.2f}",
            (10, ch - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (180, 230, 255),
            1,
            cv2.LINE_AA,
        )

    # Overlay hand skeleton & pinch indicator
    if hand is not None:
        for i in range(21):
            px = int(hand.landmarks[i, 0] * cw)
            py = int(hand.landmarks[i, 1] * ch)
            cv2.circle(cam, (px, py), 3, (90, 255, 160), -1, cv2.LINE_AA)
        mx = int(hand.pinch_midpoint[0] * cw)
        my = int(hand.pinch_midpoint[1] * ch)
        pinch_color = (60, 240, 120) if state.gesture.is_pinching else (180, 180, 180)
        cv2.circle(cam, (mx, my), 12 if state.gesture.is_pinching else 7, pinch_color, 2, cv2.LINE_AA)

        if state.gesture.close_progress > 0.02:
            cv2.ellipse(
                cam,
                (mx, my),
                (28, 28),
                -90,
                0,
                int(360 * state.gesture.close_progress),
                (50, 60, 255),
                4,
                cv2.LINE_AA,
            )

    # Desktop map panel (right side, 480x360)
    map_panel = np.full((360, 480, 3), (20, 22, 30), dtype=np.uint8)
    mw = max(1, monitor.logical_width)
    mh = max(1, monitor.logical_height)
    pad = 16
    scale = min((480 - 2 * pad) / mw, (300 - 2 * pad) / mh)
    ox = int((480 - mw * scale) * 0.5)
    oy = 16

    cv2.rectangle(
        map_panel,
        (ox, oy),
        (ox + int(mw * scale), oy + int(mh * scale)),
        (65, 72, 92),
        1,
    )

    locked_addr = state.snap.window.address if (state.snap and state.snap.window) else None
    pending_addr = window_zone_update.pending_address if window_zone_update is not None else None
    win_scores = window_zone_update.window_scores if window_zone_update is not None else {}

    draw_windows = sort_windows_active_first(windows)
    for win in reversed(draw_windows):
        x1 = ox + int((win.x - monitor.x) * scale)
        y1 = oy + int((win.y - monitor.y) * scale)
        x2 = ox + int((win.right - monitor.x) * scale)
        y2 = oy + int((win.bottom - monitor.y) * scale)
        is_dragging = win.address == state.dragging_address
        is_target = win.address == locked_addr
        is_pending = (
            win.address == pending_addr
            and window_zone_update is not None
            and window_zone_update.is_switching
        )
        fill = (48, 72, 92) if is_dragging else ((55, 88, 108) if is_target else (34, 38, 52))
        if is_dragging:
            border = (60, 215, 255)
        elif is_target:
            border = (90, 240, 255)
        elif is_pending:
            border = (120, 200, 255)
        elif win.focused:
            border = (130, 190, 120)
        else:
            border = (80, 88, 110)
        cv2.rectangle(map_panel, (x1, y1), (x2, y2), fill, -1)
        cv2.rectangle(map_panel, (x1, y1), (x2, y2), border, 2 if (is_dragging or is_target or is_pending) else 1)
        if is_pending and window_zone_update is not None:
            bar_w = max(2, int((x2 - x1) * window_zone_update.switch_progress))
            cv2.rectangle(map_panel, (x1, y1), (x1 + bar_w, min(y2, y1 + 4)), (120, 220, 255), -1)

        base_lbl = (win.app_class or win.title)[:14]
        label = f"{base_lbl} {win_scores[win.address]*100:.0f}%" if win.address in win_scores else base_lbl
        cv2.putText(
            map_panel,
            label,
            (x1 + 5, min(y2 - 5, y1 + 16)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (235, 240, 250) if is_target else (165, 175, 195),
            1,
            cv2.LINE_AA,
        )

    # Overlay subtle cols x rows grid & gaze heat when WindowZoneBinder is active
    if window_zone_update is not None:
        lay = window_zone_update.layout
        zprobs = window_zone_update.zone_probs
        for r in range(lay.rows):
            for c in range(lay.cols):
                idx_c = r * lay.cols + c
                cx1 = ox + int((c / float(lay.cols)) * mw * scale)
                cy1 = oy + int((r / float(lay.rows)) * mh * scale)
                cx2 = ox + int(((c + 1) / float(lay.cols)) * mw * scale)
                cy2 = oy + int(((r + 1) / float(lay.rows)) * mh * scale)
                owner = lay.cell_owner[idx_c] if idx_c < len(lay.cell_owner) else None
                if owner is not None and owner == locked_addr:
                    cv2.rectangle(map_panel, (cx1 + 1, cy1 + 1), (cx2 - 1, cy2 - 1), (85, 210, 235), 1)
                else:
                    cv2.rectangle(map_panel, (cx1, cy1), (cx2, cy2), (48, 54, 72), 1)
                if idx_c < len(zprobs) and float(zprobs[idx_c]) >= 0.10:
                    rad = min(7, max(2, int(2 + 6 * float(zprobs[idx_c]))))
                    cv2.circle(map_panel, ((cx1 + cx2) // 2, (cy1 + cy2) // 2), rad, (95, 225, 255), 1, cv2.LINE_AA)

    # Draw true unfiltered-by-window-clamping gaze dot on desktop map
    if state.snap is not None:
        rx = ox + int((state.snap.raw_x - monitor.x) * scale)
        ry = oy + int((state.snap.raw_y - monitor.y) * scale)
        cv2.circle(map_panel, (rx, ry), 7, (70, 240, 255), -1, cv2.LINE_AA)
        cv2.circle(map_panel, (rx, ry), 11, (70, 240, 255), 1, cv2.LINE_AA)

    mode_tag = (
        f"{'DRY-RUN | ' if dry_run else ''}"
        f"{'TRACE | ' if trace_cursor else ''}"
        f"{'PAUSED | ' if state.paused else ''}"
        f"{feature_mode}"
    )
    cv2.putText(map_panel, mode_tag, (12, 316), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (150, 220, 255), 1, cv2.LINE_AA)
    cv2.putText(
        map_panel,
        f"Gesture: {state.gesture.label} | FPS: {fps:.1f}",
        (12, 336),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (180, 240, 190),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        map_panel,
        f"Last: {state.last_action[:46]}",
        (12, 353),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (225, 225, 235),
        1,
        cv2.LINE_AA,
    )

    return np.hstack([cam, map_panel])
