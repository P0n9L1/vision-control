"""Tests for customizable GestureBindings, hand-driven window dragging, peace scroll, and snap actions."""

import numpy as np
import pytest

from vision.bindings import ActionId, GestureBindings, GestureId
from vision.config import VisionConfig
from vision.controller import VisionController
from vision.os_backend.mock import MockOSBackend
from vision.perception.gesture_engine import GestureEngine
from vision.perception.tracker import HandObservation


def _hand(
    pinch_ratio: float = 0.8,
    pinch_xy: tuple[float, float] = (0.5, 0.5),
    palm_xy: tuple[float, float] = (0.5, 0.5),
    fingers: tuple[bool, bool, bool, bool] = (True, True, True, True),
    is_tight_fist: bool = False,
) -> HandObservation:
    return HandObservation(
        landmarks=np.zeros((21, 3), dtype=np.float32),
        handedness="Right",
        palm_size=0.15,
        pinch_ratio=pinch_ratio,
        pinch_midpoint=pinch_xy,
        wrist_xy=palm_xy,
        palm_center_xy=palm_xy,
        fingers_extended=fingers,
        is_tight_fist=is_tight_fist,
    )


def test_gesture_bindings_defaults_validation_and_roundtrip(tmp_path):
    gb = GestureBindings()
    assert gb.get_action(GestureId.PINCH_DRAG) == ActionId.MOVE_WINDOW
    assert gb.get_action(GestureId.PEACE_SCROLL) == ActionId.SCROLL
    assert gb.get_action(GestureId.PALM_SWIPE_LEFT) == ActionId.SNAP_LEFT
    assert gb.get_action(GestureId.PALM_SWIPE_RIGHT) == ActionId.SNAP_RIGHT

    with pytest.raises(ValueError):
        gb.set_binding("unknown_gesture", "scroll")
    with pytest.raises(ValueError):
        gb.set_binding("pinch_drag", "unknown_action")

    gb.set_binding(GestureId.PINCH_DRAG, ActionId.SCROLL)
    gb.set_binding("double_pinch", "toggle_maximize")
    save_p = tmp_path / "gesture_bindings.json"
    gb.save(save_p)

    loaded = GestureBindings.load(save_p)
    assert loaded.get_action(GestureId.PINCH_DRAG) == ActionId.SCROLL
    assert loaded.get_action(GestureId.DOUBLE_PINCH) == ActionId.TOGGLE_MAXIMIZE
    assert loaded.get_action(GestureId.PEACE_HOLD) == ActionId.TOGGLE_PAUSE


def test_controller_hand_drag_window_even_when_gaze_moves():
    cfg = VisionConfig(
        dry_run=False,
        auto_focus_on_gaze=False,
        pinch_drag_threshold=0.04,
        drag_gain_x=1.0,
        drag_gain_y=1.0,
    )
    backend = MockOSBackend()
    ctrl = VisionController(backend, cfg, gesture_engine=GestureEngine(cfg, onnx_path=None), bindings=GestureBindings())

    wins = backend.get_windows()
    target_w = next(w for w in wins if w.address == "0x2")
    orig_x, orig_y = target_w.x, target_w.y

    # Look at 0x2 (1200, 200) -> arm + latch pinch drag and move hand (-0.10, +0.10)
    ctrl.step((1200.0, 200.0), _hand(pinch_ratio=0.20, pinch_xy=(0.50, 0.50)), backend.get_windows(), 0.00)
    ctrl.step((1200.0, 200.0), _hand(pinch_ratio=0.20, pinch_xy=(0.50, 0.50)), backend.get_windows(), 0.06)
    s1 = ctrl.step((1200.0, 200.0), _hand(pinch_ratio=0.20, pinch_xy=(0.45, 0.55)), backend.get_windows(), 0.11)
    assert s1.dragging_address == "0x2"

    # Gaze wanders over 0x1 while hand moves further (-0.05, +0.05) -> 0x2 keeps moving!
    s2 = ctrl.step((200.0, 500.0), _hand(pinch_ratio=0.20, pinch_xy=(0.40, 0.60)), backend.get_windows(), 0.16)
    assert s2.dragging_address == "0x2"

    ctrl.step((200.0, 500.0), _hand(pinch_ratio=0.80, pinch_xy=(0.40, 0.60)), backend.get_windows(), 0.21)
    s3 = ctrl.step((200.0, 500.0), _hand(pinch_ratio=0.80, pinch_xy=(0.40, 0.60)), backend.get_windows(), 0.35)
    assert s3.dragging_address is None

    moved = next(w for w in backend.get_windows() if w.address == "0x2")
    assert moved.floating is True
    assert moved.x < orig_x
    assert moved.y > orig_y


def test_controller_peace_scroll_and_snap_halves():
    cfg = VisionConfig(
        dry_run=False,
        auto_focus_on_gaze=False,
        peace_scroll_threshold=0.03,
        scroll_sensitivity=30.0,
        swipe_side_velocity=0.8,
        gesture_cooldown_ms=50.0,
    )
    backend = MockOSBackend()
    ctrl = VisionController(backend, cfg, gesture_engine=GestureEngine(cfg, onnx_path=None), bindings=GestureBindings())

    # Peace vertical motion scrolls 0x2
    peace_f = (True, True, False, False)
    ctrl.step((1200.0, 200.0), _hand(pinch_ratio=0.80, palm_xy=(0.50, 0.50), fingers=peace_f), backend.get_windows(), 0.00)
    ctrl.step((1200.0, 200.0), _hand(pinch_ratio=0.80, palm_xy=(0.50, 0.65), fingers=peace_f), backend.get_windows(), 0.08)
    assert any(a.startswith("scroll:-") for a in backend.actions_log)

    # Reset peace pose cleanly
    ctrl.step((1200.0, 200.0), _hand(pinch_ratio=0.80, palm_xy=(0.60, 0.50), fingers=(True, True, True, True)), backend.get_windows(), 0.50)

    # Swipe left -> SNAP_LEFT
    for i in range(6):
        ctrl.step(
            (1200.0, 200.0),
            _hand(pinch_ratio=0.85, palm_xy=(0.75 - i * 0.05, 0.50), fingers=(True, True, True, True)),
            backend.get_windows(),
            1.00 + i * 0.03,
        )
    assert "snap:0x2:left" in backend.actions_log

    # 0x2 now sits on the left half; look at (300, 200) -> swipe right -> SNAP_RIGHT
    for i in range(6):
        ctrl.step(
            (300.0, 200.0),
            _hand(pinch_ratio=0.85, palm_xy=(0.30 + i * 0.05, 0.50), fingers=(True, True, True, True)),
            backend.get_windows(),
            1.60 + i * 0.03,
        )
    assert "snap:0x2:right" in backend.actions_log

    # Look at snapped right-half 0x2 (1400, 200) after swipe history window expires -> swipe right again toggles snap OFF
    ctrl.step((1400.0, 200.0), _hand(pinch_ratio=0.85, palm_xy=(0.30, 0.50)), backend.get_windows(), 2.15)
    for i in range(6):
        ctrl.step(
            (1400.0, 200.0),
            _hand(pinch_ratio=0.85, palm_xy=(0.30 + i * 0.05, 0.50), fingers=(True, True, True, True)),
            backend.get_windows(),
            2.25 + i * 0.03,
        )
    assert "unsnap:0x2:right" in backend.actions_log
    restored = next(w for w in backend.get_windows() if w.address == "0x2")
    assert (restored.x, restored.y, restored.width, restored.height, restored.floating) == (
        960,
        40,
        950,
        510,
        False,
    )


def test_controller_custom_bindings_override_defaults():
    cfg = VisionConfig(dry_run=False, auto_focus_on_gaze=False, double_pinch_window_ms=300.0, close_hold_ms=200.0, swipe_side_velocity=0.8)
    custom = GestureBindings()
    custom.set_binding(GestureId.DOUBLE_PINCH, ActionId.TOGGLE_MAXIMIZE)
    custom.set_binding(GestureId.PALM_SWIPE_LEFT, ActionId.WORKSPACE_NEXT)
    custom.set_binding(GestureId.FIST_HOLD, ActionId.NONE)

    backend = MockOSBackend()
    ctrl = VisionController(backend, cfg, gesture_engine=GestureEngine(cfg, onnx_path=None), bindings=custom)

    # Double pinch -> toggle_maximize on 0x2
    ctrl.step((1200.0, 200.0), _hand(pinch_ratio=0.20), backend.get_windows(), 0.00)
    ctrl.step((1200.0, 200.0), _hand(pinch_ratio=0.20), backend.get_windows(), 0.06)
    ctrl.step((1200.0, 200.0), _hand(pinch_ratio=0.80), backend.get_windows(), 0.10)
    ctrl.step((1200.0, 200.0), _hand(pinch_ratio=0.20), backend.get_windows(), 0.16)
    ctrl.step((1200.0, 200.0), _hand(pinch_ratio=0.20), backend.get_windows(), 0.22)
    ctrl.step((1200.0, 200.0), _hand(pinch_ratio=0.80), backend.get_windows(), 0.26)
    assert "fullscreen:0x2" in backend.actions_log

    # Fist hold disabled -> no close
    ctrl.step((1200.0, 200.0), _hand(pinch_ratio=0.80, fingers=(False, False, False, False), is_tight_fist=True), backend.get_windows(), 1.00)
    ctrl.step((1200.0, 200.0), _hand(pinch_ratio=0.80, fingers=(False, False, False, False), is_tight_fist=True), backend.get_windows(), 1.30)
    assert not any(a.startswith("close:") for a in backend.actions_log)

    # Swipe left -> WORKSPACE_NEXT
    for i in range(6):
        ctrl.step(
            (1200.0, 200.0),
            _hand(pinch_ratio=0.85, palm_xy=(0.75 - i * 0.05, 0.50)),
            backend.get_windows(),
            2.00 + i * 0.03,
        )
    assert "workspace:+1" in backend.actions_log


def test_controller_scroll_routes_cursor_inside_target_window_and_reports_failure():
    cfg = VisionConfig(dry_run=False, auto_focus_on_gaze=False, peace_scroll_threshold=0.03, scroll_sensitivity=30.0)
    backend = MockOSBackend()
    backend.cursor = (100.0, 100.0)  # Inside 0x1, NOT inside 0x2 (x=960..1910, y=40..550)
    ctrl = VisionController(backend, cfg, gesture_engine=GestureEngine(cfg, onnx_path=None), bindings=GestureBindings())

    peace_f = (True, True, False, False)
    ctrl.step((1200.0, 200.0), _hand(pinch_ratio=0.80, palm_xy=(0.50, 0.50), fingers=peace_f), backend.get_windows(), 0.00)
    st = ctrl.step((1200.0, 200.0), _hand(pinch_ratio=0.80, palm_xy=(0.50, 0.65), fingers=peace_f), backend.get_windows(), 0.08)

    win2 = next(w for w in backend.get_windows() if w.address == "0x2")
    assert win2.contains(*backend.cursor)
    assert any(a.startswith("move_cursor:") for a in backend.actions_log)
    assert any(a.startswith("scroll:-") for a in backend.actions_log)
    assert st.last_action.startswith("Scroll (")

    # When backend.scroll returns False (e.g. ydotoold inactive), controller records clear hint
    backend.scroll = lambda _d: False  # type: ignore[method-assign]
    st_fail = ctrl.step((1200.0, 200.0), _hand(pinch_ratio=0.80, palm_xy=(0.50, 0.80), fingers=peace_f), backend.get_windows(), 0.16)
    assert st_fail.last_action == "Scroll failed (start ydotoold)"
