"""Unit tests for temporal micro-gesture recognizer."""

import numpy as np

from vision.bindings import ActionId, GestureBindings, GestureId
from vision.config import VisionConfig
from vision.perception.gesture_engine import GestureEngine, GestureEventType
from vision.perception.tracker import (
    HandObservation,
    extract_canonical_hand_features_v2,
    extract_hand_feature_vector,
    extract_hand_observation,
)


def _make_hand(
    pinch_ratio: float = 0.8,
    pinch_xy: tuple[float, float] = (0.5, 0.5),
    palm_xy: tuple[float, float] = (0.5, 0.5),
    fingers: tuple[bool, bool, bool, bool] = (True, True, True, True),
    is_tight_fist: bool = False,
    thumb_index_gap_cm: float | None = None,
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
        thumb_index_gap_cm=thumb_index_gap_cm,
    )


def test_single_and_double_pinch():
    cfg = VisionConfig(double_pinch_window_ms=300.0)
    eng = GestureEngine(cfg)

    # Single quick pinch (arming + latch >= 55ms -> release)
    eng.update(_make_hand(pinch_ratio=0.22), 0.00)
    eng.update(_make_hand(pinch_ratio=0.22), 0.06)
    eng.update(_make_hand(pinch_ratio=0.70), 0.14)
    # After double-pinch window expires, PINCH_CLICK fires
    u = eng.update(_make_hand(pinch_ratio=0.70), 0.48)
    assert u.event == GestureEventType.PINCH_CLICK

    # Double pinch inside window fires DOUBLE_PINCH immediately on 2nd release
    eng.update(_make_hand(pinch_ratio=0.22), 1.00)
    eng.update(_make_hand(pinch_ratio=0.22), 1.06)
    eng.update(_make_hand(pinch_ratio=0.70), 1.12)
    eng.update(_make_hand(pinch_ratio=0.22), 1.18)
    eng.update(_make_hand(pinch_ratio=0.22), 1.24)
    u2 = eng.update(_make_hand(pinch_ratio=0.70), 1.30)
    assert u2.event == GestureEventType.DOUBLE_PINCH


def test_pinch_drag_start_move_end():
    cfg = VisionConfig(
        pinch_drag_threshold=0.04,
        pinch_drag_hold_ms=200.0,
        pinch_drag_exit_ratio=0.64,
        pinch_release_grace_ms=100.0,
        drag_hand_loss_grace_ms=200.0,
    )
    eng = GestureEngine(cfg)

    # 1. Arm + latch pinch -> displacement triggers PINCH_DRAG_START -> MOVE -> transient glitch ignored -> sustained release -> END
    eng.update(_make_hand(pinch_ratio=0.22, pinch_xy=(0.50, 0.50)), 0.00)
    eng.update(_make_hand(pinch_ratio=0.22, pinch_xy=(0.50, 0.50)), 0.06)
    u_start = eng.update(_make_hand(pinch_ratio=0.22, pinch_xy=(0.56, 0.53)), 0.11)
    assert u_start.event == GestureEventType.PINCH_DRAG_START
    assert u_start.gesture_id == GestureId.PINCH_DRAG
    assert u_start.is_dragging and u_start.drag_dx > 0 and u_start.drag_dy > 0

    u_move = eng.update(_make_hand(pinch_ratio=0.22, pinch_xy=(0.60, 0.51)), 0.15)
    assert u_move.event == GestureEventType.PINCH_DRAG_MOVE
    assert u_move.drag_dx > 0 and u_move.drag_dy < 0

    # Brief oblique pinch jitter (0.72 for 40ms < 100ms grace) MUST NOT drop drag
    u_glitch = eng.update(_make_hand(pinch_ratio=0.72, pinch_xy=(0.60, 0.51)), 0.18)
    assert u_glitch.event == GestureEventType.NONE and u_glitch.is_dragging
    u_resume = eng.update(_make_hand(pinch_ratio=0.45, pinch_xy=(0.62, 0.52)), 0.22)
    assert u_resume.event == GestureEventType.PINCH_DRAG_MOVE and u_resume.is_dragging

    # Sustained open fingers >= pinch_release_grace_ms triggers PINCH_DRAG_END
    u_rel0 = eng.update(_make_hand(pinch_ratio=0.75, pinch_xy=(0.62, 0.52)), 0.26)
    assert u_rel0.is_dragging
    u_end = eng.update(_make_hand(pinch_ratio=0.75, pinch_xy=(0.62, 0.52)), 0.38)
    assert u_end.event == GestureEventType.PINCH_DRAG_END

    # 2. Stationary hold past pinch_drag_hold_ms triggers drag; brief hand-loss keeps hold, prolonged loss drops
    eng.update(_make_hand(pinch_ratio=0.22, pinch_xy=(0.40, 0.40)), 1.00)
    eng.update(_make_hand(pinch_ratio=0.22, pinch_xy=(0.40, 0.40)), 1.06)
    u_hold = eng.update(_make_hand(pinch_ratio=0.22, pinch_xy=(0.40, 0.40)), 1.30)
    assert u_hold.event == GestureEventType.PINCH_DRAG_START
    u_lost_short = eng.update(None, 1.36)
    assert u_lost_short.event == GestureEventType.NONE and u_lost_short.is_dragging
    u_lost_end = eng.update(None, 1.62)
    assert u_lost_end.event == GestureEventType.PINCH_DRAG_END


def test_peace_scroll_and_steady_pause_hold():
    cfg = VisionConfig(peace_scroll_threshold=0.035, pause_hold_ms=500.0, scroll_sensitivity=30.0)
    eng = GestureEngine(cfg)
    peace_fingers = (True, True, False, False)

    # Steady peace hold -> pause toggle after 500ms
    u1 = eng.update(_make_hand(pinch_ratio=0.80, palm_xy=(0.50, 0.50), fingers=peace_fingers), 0.00)
    assert u1.event == GestureEventType.NONE
    u2 = eng.update(_make_hand(pinch_ratio=0.80, palm_xy=(0.50, 0.50), fingers=peace_fingers), 0.25)
    assert 0.4 <= u2.pause_progress <= 0.6
    u3 = eng.update(_make_hand(pinch_ratio=0.80, palm_xy=(0.50, 0.50), fingers=peace_fingers), 0.55)
    assert u3.event == GestureEventType.TOGGLE_PAUSE
    assert u3.gesture_id == GestureId.PEACE_HOLD

    # Peace vertical motion -> vertical scroll (not pause)
    eng.update(_make_hand(pinch_ratio=0.80, palm_xy=(0.50, 0.50), fingers=peace_fingers), 1.50)
    u_scr = eng.update(_make_hand(pinch_ratio=0.80, palm_xy=(0.50, 0.62), fingers=peace_fingers), 1.56)
    assert u_scr.event == GestureEventType.PEACE_SCROLL
    assert u_scr.gesture_id == GestureId.PEACE_SCROLL
    assert u_scr.scroll_delta < 0
    assert u_scr.pause_progress == 0.0


def test_swipe_down_minimize():
    cfg = VisionConfig(swipe_down_velocity=0.8)
    eng = GestureEngine(cfg)

    events = []
    for i in range(6):
        t = i * 0.03
        y = 0.25 + i * 0.045  # fast downward palm motion
        u = eng.update(_make_hand(pinch_ratio=0.9, palm_xy=(0.5, y)), t)
        events.append(u.event)
    assert GestureEventType.SWIPE_DOWN in events


def test_fist_close_safety_hold():
    cfg = VisionConfig(close_hold_ms=500.0)
    eng = GestureEngine(cfg)
    fist = _make_hand(pinch_ratio=0.7, fingers=(False, False, False, False), is_tight_fist=True)

    u1 = eng.update(fist, 0.0)
    assert u1.event == GestureEventType.NONE
    u2 = eng.update(fist, 0.25)
    assert 0.4 <= u2.close_progress <= 0.6
    u3 = eng.update(fist, 0.55)
    assert u3.event == GestureEventType.CLOSE_HOLD


def test_relaxed_hand_does_not_trigger_close():
    cfg = VisionConfig(close_hold_ms=500.0)
    eng = GestureEngine(cfg)
    relaxed = _make_hand(pinch_ratio=0.7, fingers=(False, False, False, False), is_tight_fist=False)

    for i in range(25):
        u = eng.update(relaxed, i * 0.05)
        assert u.event == GestureEventType.NONE
        assert u.close_progress == 0.0


def _build_hand_landmarks(tight_fist: bool) -> np.ndarray:
    lm = np.zeros((21, 3), dtype=np.float32)
    lm[0] = [0.50, 0.80, 0.0]   # wrist
    lm[5] = [0.44, 0.62, 0.0]   # index mcp
    lm[9] = [0.50, 0.60, 0.0]   # middle mcp (palm_size = 0.20)
    lm[13] = [0.55, 0.62, 0.0]  # ring mcp
    lm[17] = [0.60, 0.65, 0.0]  # pinky mcp

    if tight_fist:
        # PIPs high, tips curled tightly back down toward MCPs; thumb tucked across PIPs
        for mcp, pip, tip in ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)):
            lm[pip] = [lm[mcp, 0], lm[mcp, 1] - 0.08, 0.0]
            lm[tip] = [lm[mcp, 0], lm[mcp, 1] + 0.03, 0.0]
        lm[4] = [0.47, 0.56, 0.0]
    else:
        # Relaxed resting curl: tips slightly past PIPs (<=1.1x) & well away from MCPs
        for mcp, pip, tip in ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)):
            lm[pip] = [lm[mcp, 0], lm[mcp, 1] - 0.10, 0.0]
            lm[tip] = [lm[mcp, 0], lm[mcp, 1] - 0.14, 0.0]
        lm[4] = [0.32, 0.66, 0.0]
    return lm


def test_extract_hand_observation_fist_vs_relaxed_and_feature_invariance():
    relaxed_obs = extract_hand_observation(_build_hand_landmarks(tight_fist=False))
    assert relaxed_obs.fingers_extended == (False, False, False, False)
    assert relaxed_obs.is_tight_fist is False

    fist_lm = _build_hand_landmarks(tight_fist=True)
    fist_obs = extract_hand_observation(fist_lm)
    assert fist_obs.is_tight_fist is True

    f1 = extract_hand_feature_vector(fist_obs)
    assert f1.shape == (78,)
    assert f1.dtype == np.float32

    # Translate and scale landmarks -> 78-d feature vector must remain identical
    transformed_lm = fist_lm * 1.45 + np.array([0.12, -0.08, 0.03], dtype=np.float32)
    f2 = extract_hand_feature_vector(extract_hand_observation(transformed_lm))
    assert np.allclose(f1, f2, atol=1e-4)


def test_single_frame_pinch_spike_is_rejected():
    cfg = VisionConfig(pinch_enter_hold_ms=55.0)
    eng = GestureEngine(cfg)

    u_arm = eng.update(_make_hand(pinch_ratio=0.20), 0.00)
    assert not u_arm.is_pinching
    assert u_arm.label == "pinch_arming"

    u_rel = eng.update(_make_hand(pinch_ratio=0.75), 0.02)
    assert not u_rel.is_pinching
    assert u_rel.event == GestureEventType.NONE

    u_late = eng.update(_make_hand(pinch_ratio=0.75), 0.60)
    assert u_late.event == GestureEventType.NONE


def test_fist_closing_does_not_trigger_false_pinch():
    cfg = VisionConfig()
    eng = GestureEngine(cfg)
    fist_tight = _make_hand(
        pinch_ratio=0.20,
        fingers=(False, False, False, False),
        is_tight_fist=True,
    )
    u1 = eng.update(fist_tight, 0.00)
    u2 = eng.update(fist_tight, 0.10)
    assert not u1.is_pinching and not u2.is_pinching
    assert u2.label == "close_hold"


def test_neural_non_pinch_probs_block_false_pinch():
    cfg = VisionConfig(pinch_neural_enter_prob=0.60, pinch_enter_hold_ms=40.0)
    eng = GestureEngine(cfg)

    # Simulate GestureNet classifying hand as mostly open_palm/idle even if geometric ratio looks tight
    eng._predict_probs = lambda _h: np.array([0.50, 0.15, 0.05, 0.25, 0.05], dtype=np.float32)  # type: ignore[method-assign]
    u1 = eng.update(_make_hand(pinch_ratio=0.20), 0.00)
    u2 = eng.update(_make_hand(pinch_ratio=0.20), 0.08)
    assert not u1.is_pinching and not u2.is_pinching

    # When neural p_pinch clears threshold cleanly, pinch latches
    eng._predict_probs = lambda _h: np.array([0.05, 0.85, 0.02, 0.05, 0.03], dtype=np.float32)  # type: ignore[method-assign]
    eng.update(_make_hand(pinch_ratio=0.20), 0.20)
    u_ok = eng.update(_make_hand(pinch_ratio=0.20), 0.26)
    assert u_ok.is_pinching


def test_disabled_gestures_suppress_events_and_speed_up_single_pinch():
    cfg = VisionConfig(double_pinch_window_ms=400.0, close_hold_ms=300.0)
    gb = GestureBindings()
    gb.disable(GestureId.FIST_HOLD)
    gb.disable(GestureId.DOUBLE_PINCH)
    gb.disable(GestureId.PINCH_DRAG)
    eng = GestureEngine(cfg, bindings=gb)

    # 1. Fist disabled -> zero close_progress and zero CLOSE_HOLD
    fist = _make_hand(pinch_ratio=0.70, fingers=(False, False, False, False), is_tight_fist=True)
    u_fist = eng.update(fist, 0.00)
    u_fist2 = eng.update(fist, 0.40)
    assert u_fist.close_progress == 0.0 and u_fist2.close_progress == 0.0
    assert u_fist2.event == GestureEventType.NONE

    # 2. Double pinch disabled -> single PINCH_CLICK fires immediately on release (no 400ms wait)
    eng.update(_make_hand(pinch_ratio=0.22), 1.00)
    eng.update(_make_hand(pinch_ratio=0.22), 1.06)
    u_click = eng.update(_make_hand(pinch_ratio=0.75), 1.12)
    assert u_click.event == GestureEventType.PINCH_CLICK
    assert u_click.gesture_id == GestureId.PINCH_CLICK

    # 3. All pinch gestures disabled -> pinch never arms or latches
    gb.disable(GestureId.PINCH_CLICK)
    u_dis1 = eng.update(_make_hand(pinch_ratio=0.20), 2.00)
    u_dis2 = eng.update(_make_hand(pinch_ratio=0.20), 2.08)
    assert not u_dis1.is_pinching and not u_dis2.is_pinching
    assert u_dis2.event == GestureEventType.NONE


def _build_metric_world_hand(thumb_xyz, index_xyz) -> np.ndarray:
    w = np.zeros((21, 3), dtype=np.float32)
    w[0] = [0.00, 0.00, 0.00]
    w[1] = [-0.025, 0.020, 0.00]
    w[2] = [-0.045, 0.045, 0.00]
    w[3] = [-0.055, 0.070, 0.00]
    w[4] = list(thumb_xyz)
    w[5] = [-0.030, 0.085, 0.00]
    w[6] = [-0.032, 0.115, 0.00]
    w[7] = [-0.034, 0.135, 0.00]
    w[8] = list(index_xyz)
    w[9] = [0.000, 0.090, 0.00]
    w[10] = [0.000, 0.130, 0.00]
    w[11] = [0.000, 0.155, 0.00]
    w[12] = [0.000, 0.175, 0.00]
    w[13] = [0.022, 0.085, 0.00]
    w[14] = [0.024, 0.120, 0.00]
    w[15] = [0.025, 0.145, 0.00]
    w[16] = [0.026, 0.165, 0.00]
    w[17] = [0.042, 0.078, 0.00]
    w[18] = [0.045, 0.105, 0.00]
    w[19] = [0.047, 0.125, 0.00]
    w[20] = [0.049, 0.142, 0.00]
    return w


def _project_2d_from_world(world_xyz: np.ndarray) -> np.ndarray:
    lm = np.zeros((21, 3), dtype=np.float32)
    lm[:, 0] = 0.50 + world_xyz[:, 0] * 1.5
    lm[:, 1] = 0.65 - world_xyz[:, 1] * 1.5
    lm[:, 2] = world_xyz[:, 2]
    return lm


def test_3d_world_landmarks_rejects_depth_separated_pinch_and_detects_angled_touch():
    cfg = VisionConfig(pinch_enter_hold_ms=40.0, pinch_max_gap_cm=3.0, pinch_ratio_enter=0.29)
    eng = GestureEngine(cfg)
    # Even if neural network confuses pose with idle, clear 3D geometry decides cleanly
    eng._predict_probs = lambda _h: np.array([0.65, 0.25, 0.02, 0.05, 0.03], dtype=np.float32)  # type: ignore[method-assign]

    # 1. Thumb and index aligned in 2D (x, y) but 4.5 cm apart in Z -> MUST NOT pinch!
    w_sep = _build_metric_world_hand(thumb_xyz=(-0.035, 0.150, 0.045), index_xyz=(-0.035, 0.150, 0.000))
    obs_sep = extract_hand_observation(_project_2d_from_world(w_sep), world_landmarks=w_sep)
    assert obs_sep.thumb_index_gap_cm is not None and obs_sep.thumb_index_gap_cm >= 4.0
    assert obs_sep.pinch_ratio > 0.45
    assert eng.update(obs_sep, 0.00).is_pinching is False
    assert eng.update(obs_sep, 0.06).is_pinching is False

    # 2. Hand rotated 70 deg around Y with real 2.0 cm 3D contact -> MUST pinch!
    theta = np.deg2rad(70.0)
    rot_y = np.array(
        [[np.cos(theta), 0.0, np.sin(theta)], [0.0, 1.0, 0.0], [-np.sin(theta), 0.0, np.cos(theta)]],
        dtype=np.float32,
    )
    w_touch = _build_metric_world_hand(thumb_xyz=(-0.035, 0.138, 0.000), index_xyz=(-0.035, 0.158, 0.000))
    w_rot = w_touch @ rot_y.T
    obs_rot = extract_hand_observation(_project_2d_from_world(w_rot), world_landmarks=w_rot)
    assert obs_rot.thumb_index_gap_cm is not None and obs_rot.thumb_index_gap_cm < 2.2
    assert eng.update(obs_rot, 0.20).label == "pinch_arming"
    assert eng.update(obs_rot, 0.26).is_pinching is True


def test_3d_canonical_hand_features_v2_rotation_invariant():
    w = _build_metric_world_hand(thumb_xyz=(-0.035, 0.138, 0.000), index_xyz=(-0.035, 0.158, 0.000))
    obs1 = extract_hand_observation(_project_2d_from_world(w), handedness="Right", world_landmarks=w)
    f1 = extract_canonical_hand_features_v2(obs1)
    assert f1.shape == (78,) and f1.dtype == np.float32

    # Arbitrary 3D rotation + translation + scale on world coordinates
    a, b = 0.75, -0.55
    r1 = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]], dtype=np.float32)
    r2 = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]], dtype=np.float32)
    w_tf = (w @ (r2 @ r1).T) * 1.35 + np.array([0.2, -0.4, 0.1], dtype=np.float32)
    obs2 = extract_hand_observation(_project_2d_from_world(w), handedness="Right", world_landmarks=w_tf)
    f2 = extract_canonical_hand_features_v2(obs2)
    assert np.allclose(f1, f2, atol=1e-4)


def test_palm_swipe_triggers_reliably_even_with_neural_idle_blur():
    cfg = VisionConfig(swipe_down_velocity=0.55, swipe_side_velocity=0.65, swipe_min_displacement=0.10, gesture_cooldown_ms=100.0)
    eng = GestureEngine(cfg)
    # Simulate GestureNet predicting high idle due to fast swipe motion blur while 3D fingers stay extended
    eng._predict_probs = lambda _h: np.array([0.65, 0.05, 0.02, 0.25, 0.03], dtype=np.float32)  # type: ignore[method-assign]

    # Swipe Right (~15% screen width over 150ms)
    events = [
        eng.update(_make_hand(pinch_ratio=0.80, palm_xy=(0.35 + i * 0.038, 0.50), fingers=(True, True, True, True)), i * 0.035).event
        for i in range(5)
    ]
    assert GestureEventType.SWIPE_RIGHT in events

    # Cooldown settle then Swipe Left
    eng.update(_make_hand(pinch_ratio=0.80, palm_xy=(0.65, 0.50), fingers=(True, True, True, True)), 0.50)
    events_l = [
        eng.update(_make_hand(pinch_ratio=0.80, palm_xy=(0.65 - i * 0.038, 0.50), fingers=(True, True, True, True)), 0.55 + i * 0.035).event
        for i in range(5)
    ]
    assert GestureEventType.SWIPE_LEFT in events_l

    # Cooldown settle then Swipe Down
    eng.update(_make_hand(pinch_ratio=0.80, palm_xy=(0.50, 0.25), fingers=(True, True, True, True)), 1.00)
    events_d = [
        eng.update(_make_hand(pinch_ratio=0.80, palm_xy=(0.50, 0.25 + i * 0.035), fingers=(True, True, True, True)), 1.05 + i * 0.035).event
        for i in range(5)
    ]
    assert GestureEventType.SWIPE_DOWN in events_d


def test_pinch_drag_stops_on_finger_opening_even_with_lagging_neural_ema():
    cfg = VisionConfig(
        pinch_enter_hold_ms=40.0,
        pinch_drag_threshold=0.03,
        pinch_drag_exit_ratio=0.44,
        pinch_release_grace_ms=40.0,
        pinch_max_gap_cm=3.0,
    )
    eng = GestureEngine(cfg)
    # Simulate lagging GestureNet EMA stubbornly predicting high pinch probability
    eng._predict_probs = lambda _h: np.array([0.05, 0.85, 0.02, 0.05, 0.03], dtype=np.float32)  # type: ignore[method-assign]

    # Arm, latch, and enter drag while moving
    eng.update(_make_hand(pinch_ratio=0.22, pinch_xy=(0.40, 0.40), thumb_index_gap_cm=1.5), 0.00)
    eng.update(_make_hand(pinch_ratio=0.22, pinch_xy=(0.40, 0.40), thumb_index_gap_cm=1.5), 0.05)
    u_start = eng.update(_make_hand(pinch_ratio=0.22, pinch_xy=(0.45, 0.44), thumb_index_gap_cm=1.5), 0.10)
    assert u_start.event == GestureEventType.PINCH_DRAG_START

    u_move = eng.update(_make_hand(pinch_ratio=0.23, pinch_xy=(0.50, 0.48), thumb_index_gap_cm=1.6), 0.13)
    assert u_move.event == GestureEventType.PINCH_DRAG_MOVE
    assert u_move.drag_dx > 0.0 and u_move.drag_dy > 0.0

    # When hand stops, EMA drag velocity drops immediately to zero (no coasting)
    u_still = eng.update(_make_hand(pinch_ratio=0.23, pinch_xy=(0.50, 0.48), thumb_index_gap_cm=1.6), 0.16)
    assert u_still.event == GestureEventType.PINCH_DRAG_MOVE
    assert u_still.drag_dx == 0.0 and u_still.drag_dy == 0.0

    # Opening-motion freeze: rapid ratio jump while fingers unpinch shifts midpoint, must NOT emit PINCH_DRAG_MOVE
    u_opening = eng.update(_make_hand(pinch_ratio=0.38, pinch_xy=(0.56, 0.54), thumb_index_gap_cm=2.6), 0.19)
    assert u_opening.event == GestureEventType.NONE
    assert u_opening.drag_dx == 0.0 and u_opening.drag_dy == 0.0

    # Cross pinch_drag_exit_ratio (0.46 >= 0.44) even while neural p_pinch=0.85 -> exits after 40ms grace
    u_rel0 = eng.update(_make_hand(pinch_ratio=0.46, pinch_xy=(0.58, 0.56), thumb_index_gap_cm=3.2), 0.22)
    assert u_rel0.is_dragging and u_rel0.event == GestureEventType.NONE and u_rel0.drag_dx == 0.0
    u_rel_end = eng.update(_make_hand(pinch_ratio=0.46, pinch_xy=(0.59, 0.57), thumb_index_gap_cm=3.2), 0.27)
    assert u_rel_end.event == GestureEventType.PINCH_DRAG_END

    # 3D metric gap release (>= pinch_max_gap_cm * 1.25 = 3.75 cm) also releases even if 2D ratio looks small
    eng.update(_make_hand(pinch_ratio=0.22, pinch_xy=(0.40, 0.40), thumb_index_gap_cm=1.5), 1.00)
    eng.update(_make_hand(pinch_ratio=0.22, pinch_xy=(0.40, 0.40), thumb_index_gap_cm=1.5), 1.05)
    assert eng.update(_make_hand(pinch_ratio=0.22, pinch_xy=(0.46, 0.46), thumb_index_gap_cm=1.5), 1.10).event == GestureEventType.PINCH_DRAG_START
    eng.update(_make_hand(pinch_ratio=0.30, pinch_xy=(0.48, 0.48), thumb_index_gap_cm=3.9), 1.13)
    u_gap_end = eng.update(_make_hand(pinch_ratio=0.30, pinch_xy=(0.48, 0.48), thumb_index_gap_cm=3.9), 1.18)
    assert u_gap_end.event == GestureEventType.PINCH_DRAG_END


def test_peace_scroll_inertia_off_vs_coasting_and_braking():
    peace_f = (True, True, False, False)

    # 1. Default scroll_inertia=0.0: instant stop on pause or when fingers leave peace despite neural EMA lag
    cfg_off = VisionConfig(peace_scroll_threshold=0.03, scroll_sensitivity=30.0, scroll_inertia=0.0)
    eng_off = GestureEngine(cfg_off)
    eng_off._predict_probs = lambda _h: np.array([0.05, 0.02, 0.02, 0.01, 0.90], dtype=np.float32)  # type: ignore[method-assign]

    eng_off.update(_make_hand(pinch_ratio=0.80, palm_xy=(0.50, 0.50), fingers=peace_f), 0.00)
    u_scroll = eng_off.update(_make_hand(pinch_ratio=0.80, palm_xy=(0.50, 0.62), fingers=peace_f), 0.04)
    assert u_scroll.event == GestureEventType.PEACE_SCROLL and u_scroll.scroll_delta < 0

    # Hand stops -> zero ticks immediately
    u_stop = eng_off.update(_make_hand(pinch_ratio=0.80, palm_xy=(0.50, 0.62), fingers=peace_f), 0.08)
    assert u_stop.scroll_delta == 0

    # Fingers splay/curl -> even with lagging p_peace=0.90, must exit peace scroll immediately
    u_splay = eng_off.update(_make_hand(pinch_ratio=0.80, palm_xy=(0.50, 0.68), fingers=(True, True, True, True)), 0.12)
    assert u_splay.event != GestureEventType.PEACE_SCROLL and u_splay.scroll_delta == 0

    # 2. Configurable scroll_inertia=0.80: flick emits decaying coast ticks, brakes immediately on pinch
    cfg_on = VisionConfig(peace_scroll_threshold=0.03, scroll_sensitivity=30.0, scroll_inertia=0.80)
    eng_on = GestureEngine(cfg_on)
    eng_on.update(_make_hand(pinch_ratio=0.80, palm_xy=(0.50, 0.40), fingers=peace_f), 0.00)
    eng_on.update(_make_hand(pinch_ratio=0.80, palm_xy=(0.50, 0.52), fingers=peace_f), 0.04)
    eng_on.update(_make_hand(pinch_ratio=0.80, palm_xy=(0.50, 0.66), fingers=peace_f), 0.08)

    # Stop hand and relax fingers -> inertia keeps emitting downward (<0) coast ticks
    coast_deltas = []
    for k in range(1, 6):
        u_c = eng_on.update(_make_hand(pinch_ratio=0.80, palm_xy=(0.50, 0.66), fingers=(False, False, False, False)), 0.08 + k * 0.04)
        if u_c.event == GestureEventType.PEACE_SCROLL:
            coast_deltas.append(u_c.scroll_delta)
    assert any(d < 0 for d in coast_deltas)

    # Pinch immediately brakes remaining scroll inertia
    eng_on.update(_make_hand(pinch_ratio=0.20, palm_xy=(0.50, 0.66), fingers=(False, False, False, False)), 0.40)
    assert eng_on._scroll_vel == 0.0 and eng_on._scroll_accum == 0.0


def test_sideways_pinch_with_monocular_z_bias_and_curled_fingers_detects_and_releases():
    from vision.settings import AppSettings

    cfg = VisionConfig()
    AppSettings(pinch_sensitivity="strict").apply_to_config(cfg)
    eng = GestureEngine(cfg)
    # 2D GestureNet often misclassifies a sideways pinch as fist (0.90) or idle (0.70)
    eng._predict_probs = lambda _h: np.array([0.05, 0.03, 0.90, 0.01, 0.01], dtype=np.float32)  # type: ignore[method-assign]

    w_base = _build_metric_world_hand(thumb_xyz=(-0.035, 0.146, 0.000), index_xyz=(-0.035, 0.160, 0.000))
    # Bend non-pinching fingers casually inward (not clenched fist)
    w_base[12] = [0.000, 0.105, 0.035]
    w_base[16] = [0.024, 0.100, 0.035]
    w_base[20] = [0.045, 0.090, 0.030]

    theta = np.deg2rad(75.0)
    rot_y = np.array(
        [[np.cos(theta), 0.0, np.sin(theta)], [0.0, 1.0, 0.0], [-np.sin(theta), 0.0, np.cos(theta)]],
        dtype=np.float32,
    )
    w_side = w_base @ rot_y.T
    # Simulate 2.4 cm monocular MediaPipe depth error along camera Z between thumb and index
    w_side[4, 2] += 0.024

    obs_side = extract_hand_observation(_project_2d_from_world(w_side), world_landmarks=w_side)
    assert obs_side.palm_front_facing < 0.4
    assert obs_side.is_tight_fist is False

    assert eng.update(obs_side, 0.00).label == "pinch_arming"
    # Switch neural prediction to high idle too -> 3D sideways pinch still latches after hold
    eng._predict_probs = lambda _h: np.array([0.70, 0.15, 0.05, 0.05, 0.05], dtype=np.float32)  # type: ignore[method-assign]
    u_latch = eng.update(obs_side, 0.08)
    assert u_latch.is_pinching is True

    # Opening thumb/index in XY to ~3.8 cm releases pinch crisply
    w_open = _build_metric_world_hand(thumb_xyz=(-0.035, 0.122, 0.000), index_xyz=(-0.035, 0.160, 0.000)) @ rot_y.T
    obs_open = extract_hand_observation(_project_2d_from_world(w_open), world_landmarks=w_open)
    u_rel = eng.update(obs_open, 0.14)
    assert u_rel.is_pinching is False

    # Front-facing hand with 4.2 cm pure Z-separation MUST still be rejected
    w_front_sep = _build_metric_world_hand(thumb_xyz=(-0.035, 0.150, 0.042), index_xyz=(-0.035, 0.150, 0.000))
    obs_front_sep = extract_hand_observation(_project_2d_from_world(w_front_sep), world_landmarks=w_front_sep)
    assert obs_front_sep.palm_front_facing > 0.9
    assert eng.update(obs_front_sep, 0.90).is_pinching is False
    assert eng.update(obs_front_sep, 1.00).is_pinching is False
