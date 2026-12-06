"""Configuration dataclasses for Vision OS control."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


def default_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


@dataclass
class VisionConfig:
    """Runtime settings for perception, snapping, gestures, and OS actions."""

    camera_index: int = 0
    frame_width: int = 1920
    frame_height: int = 1080
    target_fps: int = 30
    mirror_camera: bool = True

    models_dir: Path = field(default_factory=lambda: default_project_root() / "models")
    data_dir: Path = field(default_factory=lambda: default_project_root() / "data")
    calibration_path: Path = field(
        default_factory=lambda: default_project_root() / "calibration_profile.json"
    )

    # One-Euro Filter parameters (in normalized [0..1] screen units) + fixation deadzone
    gaze_min_cutoff: float = 0.55
    gaze_beta: float = 1.8
    gaze_d_cutoff: float = 1.0
    gaze_deadzone_px: float = 26.0

    # Window-aware magnetic snapping & discrete zone mode
    snap_margin_px: float = 56.0
    snap_hysteresis_ms: float = 220.0
    auto_focus_on_gaze: bool = False
    auto_focus_dwell_ms: float = 480.0
    default_gaze_mode: str = "zones"
    default_zone_grid: str = "6x4"
    zone_switch_dwell_ms: float = 150.0

    # Hand micro-gesture thresholds (normalized by 3D/metric palm scale)
    pinch_ratio_enter: float = 0.30
    pinch_ratio_exit: float = 0.43
    pinch_enter_hold_ms: float = 55.0
    pinch_neural_enter_prob: float = 0.60
    pinch_max_gap_cm: float = 3.3
    pinch_drag_exit_ratio: float = 0.45
    pinch_release_grace_ms: float = 40.0
    drag_hand_loss_grace_ms: float = 160.0
    double_pinch_window_ms: float = 420.0
    pinch_drag_threshold: float = 0.045
    pinch_drag_hold_ms: float = 240.0
    peace_scroll_threshold: float = 0.035
    pause_hold_ms: float = 900.0
    drag_gain_x: float = 1.65
    drag_gain_y: float = 1.65
    scroll_sensitivity: float = 28.0
    scroll_inertia: float = 0.0
    swipe_down_velocity: float = 0.55
    swipe_side_velocity: float = 0.65
    swipe_min_displacement: float = 0.10
    close_hold_ms: float = 850.0
    gesture_cooldown_ms: float = 550.0

    # Safety & debug
    dry_run: bool = False
    show_preview: bool = True
    hud_always_on_top: bool = False
    window_poll_hz: float = 10.0

    @property
    def gazenet_onnx_path(self) -> Path:
        return self.models_dir / "gazenet.onnx"

    @property
    def personal_gazenet_onnx_path(self) -> Path:
        return self.models_dir / "personal_gazenet.onnx"

    @property
    def gesturenet_onnx_path(self) -> Path:
        return self.models_dir / "gesturenet.onnx"

    @property
    def personal_gaze_data_path(self) -> Path:
        return self.data_dir / "personal_gaze.npz"

    @property
    def personal_gestures_data_path(self) -> Path:
        return self.data_dir / "personal_gestures.npz"

    @property
    def personal_session_calibration_path(self) -> Path:
        return self.calibration_path.parent / "personal_session_calibration.json"

    @property
    def gesture_bindings_path(self) -> Path:
        return self.calibration_path.parent / "gesture_bindings.json"

    @property
    def settings_path(self) -> Path:
        return self.calibration_path.parent / "vision_settings.json"

    @property
    def face_landmarker_path(self) -> Path:
        return self.models_dir / "face_landmarker.task"

    @property
    def hand_landmarker_path(self) -> Path:
        return self.models_dir / "hand_landmarker.task"
