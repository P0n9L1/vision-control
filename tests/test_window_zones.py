"""Tests for dynamic grid-to-window probability binding (WindowZoneBinder)."""

import numpy as np

from vision.bindings import GestureBindings
from vision.config import VisionConfig
from vision.controller import VisionController
from vision.os_backend.base import WindowInfo
from vision.os_backend.mock import MockOSBackend
from vision.perception.gesture_engine import GestureEngine
from vision.perception.tracker import HandObservation
from vision.window_zones import WindowZoneBinder, build_demo_window_layouts
from vision.zones import ZoneGrid


def _zone_probs_for_cell(grid: ZoneGrid, target_col: int, target_row: int, peak: float = 0.72) -> np.ndarray:
    probs = np.full((grid.count,), (1.0 - peak) / max(1, grid.count - 1), dtype=np.float64)
    probs[target_row * grid.cols + target_col] = peak
    return probs


def _hand(pinch_ratio: float = 0.8) -> HandObservation:
    return HandObservation(
        landmarks=np.zeros((21, 3), dtype=np.float32),
        handedness="Right",
        palm_size=0.15,
        pinch_ratio=pinch_ratio,
        pinch_midpoint=(0.5, 0.5),
        wrist_xy=(0.5, 0.5),
        palm_center_xy=(0.5, 0.5),
        fingers_extended=(True, True, True, True),
    )


def test_window_grid_layout_weights_and_zorder_occlusion():
    grid = ZoneGrid(1920, 1080, cols=6, rows=4)
    binder = WindowZoneBinder(grid)
    flt = WindowInfo("flt", "QuickNote", "floating", 660, 290, 600, 500, 1, focused=True, floating=True, focus_history_id=0)
    left = WindowInfo("left", "Editor", "code", 0, 0, 960, 1080, 1, focused=False, focus_history_id=1)
    right = WindowInfo("right", "Terminal", "kitty", 960, 0, 960, 1080, 1, focused=False, focus_history_id=2)
    layout = binder.build_layout([left, right, flt])

    row_sums = layout.weights.sum(axis=1) + layout.desktop_weights
    assert np.allclose(row_sums, 1.0, atol=1e-9)

    # Focused floating window sits above unfocused 'left'/'right' and owns the 4 center cells
    assert layout.window_addresses == ("flt", "left", "right")
    assert len(layout.window_cells["flt"]) == 4
    center_cell = 1 * 6 + 2
    assert layout.weights[center_cell, 0] > layout.weights[center_cell, 1]
    assert layout.cell_owner[center_cell] == "flt"

    # Switching focus to 'left' invalidates cache and puts 'left' above inactive 'flt'
    flt_unfocused = WindowInfo("flt", "QuickNote", "floating", 660, 290, 600, 500, 1, focused=False, floating=True, focus_history_id=1)
    left_focused = WindowInfo("left", "Editor", "code", 0, 0, 960, 1080, 1, focused=True, focus_history_id=0)
    layout_left_top = binder.build_layout([flt_unfocused, left_focused, right])
    assert layout_left_top is not layout
    assert layout_left_top.window_addresses == ("left", "flt", "right")
    assert layout_left_top.weights[center_cell, 0] == 1.0
    assert layout_left_top.cell_owner[center_cell] == "left"


def test_tiny_floating_window_guaranteed_nonzero_weight_and_selection():
    grid = ZoneGrid(1920, 1080, cols=6, rows=4)
    binder = WindowZoneBinder(grid)
    bg = WindowInfo("bg", "Browser", "zen", 0, 0, 1920, 1080, 1, focused=False, focus_history_id=1)
    # 120x90 < 1/8 of a 320x270 cell at (col=2, row=1)
    tiny = WindowInfo("tiny", "PiP", "mpv", 740, 360, 120, 90, 1, focused=True, floating=True, focus_history_id=0)
    windows = [tiny, bg]

    layout = binder.build_layout(windows)
    assert float(layout.weights[:, 0].sum()) > 0.0
    assert "tiny" in layout.window_cells and len(layout.window_cells["tiny"]) >= 1

    # Looking directly at tiny floating window -> tiny wins
    probs_tiny = _zone_probs_for_cell(grid, target_col=2, target_row=1, peak=0.80)
    upd_tiny = binder.update(probs_tiny, 800.0, 405.0, windows, timestamp=1.0)
    assert upd_tiny.window is not None
    assert upd_tiny.window.address == "tiny"

    # Looking elsewhere at background corner -> switches to bg after dwell
    probs_bg = _zone_probs_for_cell(grid, target_col=0, target_row=0, peak=0.85)
    binder.update(probs_bg, 120.0, 120.0, windows, timestamp=1.10)
    upd_bg = binder.update(probs_bg, 120.0, 120.0, windows, timestamp=1.30)
    assert upd_bg.window is not None
    assert upd_bg.window.address == "bg"


def test_window_aggregation_eliminates_inner_jitter_and_dwell_switches():
    grid = ZoneGrid(1920, 1080, cols=6, rows=4)
    binder = WindowZoneBinder(grid, switch_dwell_ms=130.0)
    left = WindowInfo("w_left", "Code", "code", 0, 0, 960, 1080, 1, focused=True)
    right = WindowInfo("w_right", "Term", "kitty", 960, 0, 960, 1080, 1)
    windows = [left, right]

    # Jump wildly across different cells inside 'left' window -> lock stays 100% on 'left'
    for idx, (col, row) in enumerate([(0, 0), (2, 1), (1, 3), (2, 0), (0, 2)]):
        probs = _zone_probs_for_cell(grid, col, row, peak=0.75)
        upd = binder.update(probs, (col + 0.5) * 320.0, (row + 0.5) * 270.0, windows, timestamp=1.0 + idx * 0.05)
        assert upd.window is not None and upd.window.address == "w_left"

    # Move gaze decisively into 'right' window: should NOT flip on frame 1 (pending hysteresis), then flip after 130ms
    probs_r = _zone_probs_for_cell(grid, target_col=4, target_row=2, peak=0.78)
    u1 = binder.update(probs_r, 1440.0, 675.0, windows, timestamp=2.00)
    assert u1.window is not None and u1.window.address == "w_left"
    assert u1.is_switching and u1.pending_address == "w_right"

    u2 = binder.update(probs_r, 1440.0, 675.0, windows, timestamp=2.16)
    assert u2.window is not None and u2.window.address == "w_right"
    assert not u2.is_switching


def test_empty_desktop_selection_and_layout_cache_invalidation():
    grid = ZoneGrid(1920, 1080, cols=6, rows=4)
    binder = WindowZoneBinder(grid, switch_dwell_ms=120.0)
    small_left = WindowInfo("w_left", "Term", "kitty", 0, 0, 640, 540, 1, focused=True)
    windows = [small_left]

    l1 = binder.build_layout(windows)
    l2 = binder.build_layout(windows)
    assert l1 is l2  # exact same geometry hits layout cache

    # Geometry change invalidates cache
    moved = [WindowInfo("w_left", "Term", "kitty", 640, 0, 640, 540, 1, focused=True)]
    l3 = binder.build_layout(moved)
    assert l3 is not l1

    # Looking on empty desktop right half -> desktop_prob >= 0.55 selects None
    probs_desk = _zone_probs_for_cell(grid, target_col=5, target_row=3, peak=0.80)
    upd = binder.update(probs_desk, 1700.0, 950.0, [small_left], timestamp=1.0)
    assert upd.window is None
    assert upd.desktop_prob >= 0.55

    # Lock on small_left, then close it -> cleared immediately on next frame
    probs_w = _zone_probs_for_cell(grid, target_col=0, target_row=0, peak=0.85)
    u_lock = binder.update(probs_w, 160.0, 135.0, [small_left], timestamp=2.0)
    assert u_lock.window is not None and u_lock.window.address == "w_left"
    u_closed = binder.update(probs_w, 160.0, 135.0, [], timestamp=2.02)
    assert u_closed.window is None


def test_controller_focuses_bound_window_via_snap_override():
    cfg = VisionConfig(dry_run=False, auto_focus_on_gaze=False, double_pinch_window_ms=250.0)
    backend = MockOSBackend()
    ctrl = VisionController(backend=backend, config=cfg, gesture_engine=GestureEngine(cfg, onnx_path=None), bindings=GestureBindings())
    wins = backend.get_windows()

    grid = ZoneGrid(1920, 1080, cols=6, rows=4)
    binder = WindowZoneBinder(grid)
    unfocused = next(w for w in wins if not w.focused)
    ux, uy = unfocused.center
    ucol = min(5, max(0, int(ux / 1920.0 * 6)))
    urow = min(3, max(0, int(uy / 1080.0 * 4)))
    probs = _zone_probs_for_cell(grid, ucol, urow, peak=0.85)
    wzu = binder.update(probs, ux, uy, wins, timestamp=1.0)
    assert wzu.window is not None and wzu.window.address == unfocused.address

    # Pinch down (held >= pinch_enter_hold_ms) -> release triggers PINCH_CLICK and focuses bound window
    ctrl.step((ux, uy), _hand(pinch_ratio=0.18), wins, timestamp=1.00, snap_override=wzu.to_snap_result())
    ctrl.step((ux, uy), _hand(pinch_ratio=0.18), wins, timestamp=1.06, snap_override=wzu.to_snap_result())
    ctrl.step((ux, uy), _hand(pinch_ratio=0.85), wins, timestamp=1.12, snap_override=wzu.to_snap_result())
    ctrl.step((ux, uy), _hand(pinch_ratio=0.85), wins, timestamp=1.60, snap_override=wzu.to_snap_result())
    assert f"focus:{unfocused.address}" in backend.actions_log

    demos = build_demo_window_layouts(1920, 1080)
    assert len(demos) == 3


def test_screen_zone_bounds_and_render_hud_with_window_zones():
    from vision.controller import ControlState
    from vision.os_backend.base import MonitorInfo
    from vision.perception.gesture_engine import GestureEventType, GestureUpdate
    from vision.ui import render_hud_frame

    grid = ZoneGrid(1920, 1080, cols=6, rows=4)
    z0 = grid.zones[0]
    assert z0.right == z0.x + z0.width
    assert z0.bottom == z0.y + z0.height

    binder = WindowZoneBinder(grid)
    mon = MonitorInfo(id=0, name="DP-1", x=0, y=0, width=1920, height=1080)
    wins = MockOSBackend().get_windows()
    probs = _zone_probs_for_cell(grid, 1, 1, peak=0.7)
    wzu = binder.update(probs, 400.0, 350.0, wins, timestamp=1.0)
    gest = GestureUpdate(
        event=GestureEventType.NONE,
        scroll_delta=0,
        is_pinching=False,
        close_progress=0.0,
        label="idle_relaxed",
    )
    state = ControlState(snap=wzu.to_snap_result(), gesture=gest, paused=False, last_action="Ready", last_action_time=1.0)
    frame = np.zeros((360, 480, 3), dtype=np.uint8)
    hud = render_hud_frame(
        bgr_frame=frame,
        face=None,
        hand=None,
        state=state,
        windows=wins,
        monitor=mon,
        feature_mode="personal_gazenet_v2_onnx | zones 6x4 (win-bind)",
        dry_run=True,
        fps=30.0,
        window_zone_update=wzu,
        zone_grid=grid,
    )
    assert hud.shape == (360, 960, 3)
