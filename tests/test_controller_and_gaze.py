"""End-to-end tests for VisionController, eye cropper, and Colab notebook integrity."""

import ast
import json
from pathlib import Path

import numpy as np

from vision.bindings import GestureBindings
from vision.config import VisionConfig
from vision.controller import MouseYieldGuard, VisionController
from vision.os_backend.mock import MockOSBackend
from vision.perception.collector import (
    POSTURE_PROMPTS,
    _build_head_sweep_9_points,
    _build_snake_24_points,
)
from vision.perception.gaze_model import (
    GazeEstimator,
    PersonalGazeEstimator,
    build_calibration_features,
    build_personal_meta_v2,
)
from vision.perception.gesture_engine import GestureEngine
from vision.perception.tracker import (
    FACE_PATCH_SIZE,
    FaceObservation,
    HandObservation,
    compute_corner_iris_offset,
    crop_face_patch,
    crop_normalized_eye_patch,
)


def _hand(
    pinch_ratio: float = 0.8,
    palm_xy: tuple[float, float] = (0.5, 0.5),
    fingers: tuple[bool, bool, bool, bool] = (True, True, True, True),
) -> HandObservation:
    return HandObservation(
        landmarks=np.zeros((21, 3), dtype=np.float32),
        handedness="Right",
        palm_size=0.15,
        pinch_ratio=pinch_ratio,
        pinch_midpoint=palm_xy,
        wrist_xy=palm_xy,
        palm_center_xy=palm_xy,
        fingers_extended=fingers,
    )


def test_controller_look_and_pinch_focus_then_minimize():
    backend = MockOSBackend()
    cfg = VisionConfig(double_pinch_window_ms=250.0, swipe_down_velocity=0.8)
    ctrl = VisionController(backend, cfg, gesture_engine=GestureEngine(cfg, onnx_path=None), bindings=GestureBindings())

    # Look at Terminal window (0x2: x=960..1910, y=40..550) and pinch -> focuses 0x2
    wins = backend.get_windows()
    ctrl.step((1200.0, 200.0), _hand(pinch_ratio=0.2), wins, timestamp=0.0)
    ctrl.step((1200.0, 200.0), _hand(pinch_ratio=0.2), wins, timestamp=0.06)
    ctrl.step((1200.0, 200.0), _hand(pinch_ratio=0.8), wins, timestamp=0.12)
    ctrl.step((1200.0, 200.0), _hand(pinch_ratio=0.8), wins, timestamp=0.45)
    assert "focus:0x2" in backend.actions_log

    # Now swipe down while still looking at Terminal -> minimizes 0x2
    wins = backend.get_windows()
    for i in range(6):
        ctrl.step(
            (1200.0, 200.0),
            _hand(pinch_ratio=0.9, palm_xy=(0.5, 0.2 + i * 0.05)),
            wins,
            timestamp=1.0 + i * 0.03,
        )
    assert "minimize:0x2" in backend.actions_log


def test_eye_cropper_corner_offset_and_baseline_gaze_estimator():
    gray = np.full((240, 320), 120, dtype=np.uint8)
    patch = crop_normalized_eye_patch(gray, (100.0, 100.0), (140.0, 104.0), flip_horizontal=False)
    assert patch.shape == (36, 60)
    assert patch.dtype == np.uint8

    # Centered iris -> ~0,0; iris shifted right -> +dx; iris shifted down -> +dy
    dx0, dy0 = compute_corner_iris_offset((100.0, 100.0), (140.0, 100.0), (120.0, 100.0))
    assert abs(dx0) < 1e-6 and abs(dy0) < 1e-6
    dx_r, dy_d = compute_corner_iris_offset((100.0, 100.0), (140.0, 100.0), (128.0, 104.0))
    assert dx_r > 0.15 and dy_d > 0.08

    face = FaceObservation(
        eye_a_patch=patch,
        eye_b_patch=patch,
        head_pitch=0.05,
        head_yaw=-0.1,
        head_roll=0.0,
        iris_a_rx=0.02,
        iris_a_ry=-0.01,
        iris_b_rx=0.02,
        iris_b_ry=-0.01,
        face_cx=0.5,
        face_cy=0.5,
        face_scale=0.18,
        blink_a=0.0,
        blink_b=0.0,
        blend_gaze_x=0.1,
        blend_gaze_y=-0.05,
    )
    est = GazeEstimator(onnx_path=None)
    assert not est.has_neural_model
    pred = est.predict(face)
    assert pred.feature_mode == "mediapipe_baseline"
    feat = build_calibration_features(face, pred)
    assert feat.shape == (10,)


def test_colab_notebook_valid_json_and_python_syntax():
    nb_dir = Path(__file__).resolve().parents[1] / "training"
    for name in (
        "01_train_gazenet_mpiigaze.ipynb",
        "02_train_personal_gazenet.ipynb",
        "03_train_gesturenet.ipynb",
    ):
        nb_path = nb_dir / name
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        assert len(code_cells) >= 4, name

        for idx, cell in enumerate(code_cells):
            lines = [line for line in cell["source"] if not line.lstrip().startswith("!")]
            src = "".join(lines)
            ast.parse(src, filename=f"{name}:cell_{idx}")


def test_filter_external_windows_excludes_hud_and_fullscreen_noop():
    from vision.cli import filter_external_windows
    from vision.os_backend.base import WindowInfo

    backend = MockOSBackend()
    assert backend.ensure_fullscreen_by_title("Vision Calibration") is False

    wins = [
        WindowInfo("0x1", "Vision OS Control (q=quit)", "python3", 0, 0, 960, 360, 1),
        WindowInfo("0x2", "Firefox", "firefox", 960, 0, 960, 1080, 1),
        WindowInfo("0x3", "Vision Calibration (Look at the dot)", "python3", 0, 0, 1920, 1080, 1),
    ]
    filtered = filter_external_windows(wins)
    assert [w.address for w in filtered] == ["0x2"]


def test_face_crop_v2_meta_snake24_and_estimator_autodetect():
    gray = np.full((360, 480), 140, dtype=np.uint8)
    face_patch = crop_face_patch(gray, (200.0, 140.0), (270.0, 142.0))
    assert face_patch.shape == (FACE_PATCH_SIZE, FACE_PATCH_SIZE)
    assert face_patch.dtype == np.uint8

    eye_patch = np.full((36, 60), 128, dtype=np.uint8)
    face = FaceObservation(
        eye_a_patch=eye_patch,
        eye_b_patch=eye_patch,
        head_pitch=0.1,
        head_yaw=-0.15,
        head_roll=0.04,
        iris_a_rx=0.01,
        iris_a_ry=-0.02,
        iris_b_rx=0.01,
        iris_b_ry=-0.02,
        face_cx=0.48,
        face_cy=0.53,
        face_scale=0.19,
        blink_a=0.0,
        blink_b=0.0,
        blend_gaze_x=0.05,
        blend_gaze_y=-0.03,
        face_patch=face_patch,
    )
    est = GazeEstimator(onnx_path=None)
    pred = est.predict(face)
    meta14 = build_personal_meta_v2(face, pred)
    assert meta14.shape == (14,)
    assert meta14.dtype == np.float32
    assert abs(float(meta14[10]) - 0.48) < 1e-6
    assert abs(float(meta14[11]) - 0.53) < 1e-6
    assert abs(float(meta14[12]) - 0.19) < 1e-6
    assert abs(float(meta14[13]) - 0.04) < 1e-6

    snake = _build_snake_24_points(1920, 1080)
    assert len(snake) == 24
    assert len(set(snake)) == 24

    onnx_p = Path(__file__).resolve().parents[1] / "models" / "personal_gazenet.onnx"
    if onnx_p.exists():
        pg = PersonalGazeEstimator(onnx_p)
        assert pg.feature_mode in ("personal_gazenet_onnx", "personal_gazenet_v2_onnx")
        sx, sy, zprobs = pg.predict_with_zones(face, pred, 1920, 1080)
        assert 0.0 <= sx <= 1919.0 and 0.0 <= sy <= 1079.0
        if pg._has_zone_logits:
            assert zprobs is not None and zprobs.shape == (24,) and abs(float(zprobs.sum()) - 1.0) < 1e-4
        else:
            assert zprobs is None


def test_head_sweep_9_points_and_vertical_posture_prompts():
    pts = _build_head_sweep_9_points(1920, 1080)
    assert len(pts) == 9
    assert len(set(pts)) == 9
    assert pts[0] == (960, 540)
    assert all(0 <= x < 1920 and 0 <= y < 1080 for x, y in pts)

    assert len(POSTURE_PROMPTS) >= 6
    assert "HIGHER" in POSTURE_PROMPTS[4]
    assert "LOWER" in POSTURE_PROMPTS[5]


def test_mouse_yield_guard_backs_off_on_physical_mouse_movement():
    guard = MouseYieldGuard(move_threshold_px=45.0, yield_seconds=2.0)

    # First frame sets initial cursor target -> allowed
    assert guard.should_move_cursor((100.0, 100.0), (500, 500), now=0.0) is True
    # Slight jitter (< 45 px) keeps gaze cursor active
    assert guard.should_move_cursor((505.0, 502.0), (600, 500), now=0.05) is True

    # User moves physical mouse >= 45 px -> guard backs off immediately
    assert guard.should_move_cursor((900.0, 500.0), (300, 300), now=0.20) is False
    assert guard.is_yielding(now=0.25) is True

    # Moving physical mouse again extends the yield window
    assert guard.should_move_cursor((980.0, 520.0), (300, 300), now=1.50) is False
    assert guard.should_move_cursor((985.0, 522.0), (300, 300), now=2.80) is False

    # After 2.0s of physical mouse stillness (since 1.50), gaze cursor resumes cleanly
    assert guard.is_yielding(now=3.60) is False
    assert guard.should_move_cursor((985.0, 522.0), (300, 300), now=3.60) is True
