"""Persistent user-friendly application behavior & gesture tuning settings."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

from vision.config import VisionConfig
from vision.zones import parse_grid_spec


VALID_WINDOW_MODES: tuple[str, ...] = ("compact_hud", "tray_only", "headless")
VALID_PINCH_SENSITIVITIES: tuple[str, ...] = ("strict", "balanced", "sensitive")

PINCH_SENSITIVITY_PRESETS: dict[str, dict[str, float]] = {
    "strict": {
        "pinch_ratio_enter": 0.26,
        "pinch_ratio_exit": 0.38,
        "pinch_drag_exit_ratio": 0.40,
        "pinch_release_grace_ms": 35.0,
        "pinch_enter_hold_ms": 65.0,
        "pinch_neural_enter_prob": 0.72,
        "pinch_max_gap_cm": 2.9,
    },
    "balanced": {
        "pinch_ratio_enter": 0.30,
        "pinch_ratio_exit": 0.43,
        "pinch_drag_exit_ratio": 0.45,
        "pinch_release_grace_ms": 40.0,
        "pinch_enter_hold_ms": 50.0,
        "pinch_neural_enter_prob": 0.60,
        "pinch_max_gap_cm": 3.3,
    },
    "sensitive": {
        "pinch_ratio_enter": 0.35,
        "pinch_ratio_exit": 0.48,
        "pinch_drag_exit_ratio": 0.52,
        "pinch_release_grace_ms": 55.0,
        "pinch_enter_hold_ms": 30.0,
        "pinch_neural_enter_prob": 0.45,
        "pinch_max_gap_cm": 3.8,
    },
}


@dataclass
class AppSettings:
    """User-editable application settings persisted in vision_settings.json."""

    camera: str = "auto"
    mode: str = "zones"
    grid: str = "6x4"
    mirror_camera: bool = True
    use_session_calibration: bool = True
    auto_focus_on_gaze: bool = False
    trace_cursor: bool = False
    dry_run: bool = False
    start_paused: bool = False
    pinch_sensitivity: str = "balanced"
    drag_gain_x: float = 1.65
    drag_gain_y: float = 1.65
    scroll_sensitivity: float = 28.0
    scroll_inertia: float = 0.0
    close_hold_ms: float = 850.0
    pause_hold_ms: float = 900.0
    window_mode: str = "compact_hud"
    hud_always_on_top: bool = False
    close_to_tray: bool = True
    minimize_to_tray: bool = True
    exclude_app_window_from_gaze: bool = True

    def validate(self) -> None:
        """Normalize and validate all settings; raise ValueError on invalid values."""
        self.mode = self.mode.strip().lower()
        if self.mode not in ("zones", "cursor"):
            raise ValueError(f"Invalid mode '{self.mode}'. Must be 'zones' or 'cursor'.")

        parse_grid_spec(self.grid)

        self.window_mode = self.window_mode.strip().lower()
        if self.window_mode not in VALID_WINDOW_MODES:
            raise ValueError(
                f"Invalid window_mode '{self.window_mode}'. Valid: {', '.join(VALID_WINDOW_MODES)}"
            )

        self.pinch_sensitivity = self.pinch_sensitivity.strip().lower()
        if self.pinch_sensitivity not in VALID_PINCH_SENSITIVITIES:
            raise ValueError(
                f"Invalid pinch_sensitivity '{self.pinch_sensitivity}'. "
                f"Valid: {', '.join(VALID_PINCH_SENSITIVITIES)}"
            )

        if self.drag_gain_x <= 0.0 or self.drag_gain_y <= 0.0:
            raise ValueError("drag_gain_x and drag_gain_y must be > 0.")
        if self.scroll_sensitivity <= 0.0:
            raise ValueError("scroll_sensitivity must be > 0.")
        if not (0.0 <= self.scroll_inertia <= 0.95):
            raise ValueError("scroll_inertia must be between 0.0 and 0.95.")
        if self.close_hold_ms < 100.0:
            raise ValueError("close_hold_ms must be >= 100.")
        if self.pause_hold_ms < 100.0:
            raise ValueError("pause_hold_ms must be >= 100.")

    def apply_to_config(self, cfg: VisionConfig) -> VisionConfig:
        """Apply AppSettings and pinch preset thresholds onto an existing VisionConfig."""
        self.validate()
        preset = PINCH_SENSITIVITY_PRESETS[self.pinch_sensitivity]
        cfg.mirror_camera = self.mirror_camera
        cfg.default_gaze_mode = self.mode
        cfg.default_zone_grid = self.grid
        cfg.auto_focus_on_gaze = self.auto_focus_on_gaze
        cfg.dry_run = self.dry_run
        cfg.show_preview = self.window_mode == "compact_hud"
        cfg.hud_always_on_top = self.hud_always_on_top
        cfg.pinch_ratio_enter = float(preset["pinch_ratio_enter"])
        cfg.pinch_ratio_exit = float(preset["pinch_ratio_exit"])
        cfg.pinch_drag_exit_ratio = float(preset["pinch_drag_exit_ratio"])
        cfg.pinch_release_grace_ms = float(preset["pinch_release_grace_ms"])
        cfg.pinch_enter_hold_ms = float(preset["pinch_enter_hold_ms"])
        cfg.pinch_neural_enter_prob = float(preset["pinch_neural_enter_prob"])
        cfg.pinch_max_gap_cm = float(preset["pinch_max_gap_cm"])
        cfg.drag_gain_x = float(self.drag_gain_x)
        cfg.drag_gain_y = float(self.drag_gain_y)
        cfg.scroll_sensitivity = float(self.scroll_sensitivity)
        cfg.scroll_inertia = float(self.scroll_inertia)
        cfg.close_hold_ms = float(self.close_hold_ms)
        cfg.pause_hold_ms = float(self.pause_hold_ms)
        return cfg

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)

    def save(self, path: Path) -> None:
        self.validate()
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "settings": self.to_dict()}
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> AppSettings:
        raw = json.loads(path.read_text(encoding="utf-8"))
        data = raw.get("settings", raw) if isinstance(raw, dict) else {}
        defaults = cls()
        kwargs: dict[str, Any] = {}
        for field_name, default_val in asdict(defaults).items():
            if field_name not in data:
                kwargs[field_name] = default_val
                continue
            val = data[field_name]
            if isinstance(default_val, bool):
                kwargs[field_name] = bool(val)
            elif isinstance(default_val, float):
                kwargs[field_name] = float(val)
            elif isinstance(default_val, int):
                kwargs[field_name] = int(val)
            else:
                kwargs[field_name] = str(val)
        obj = cls(**kwargs)
        obj.validate()
        return obj

    @classmethod
    def load_or_default(cls, path: Path) -> AppSettings:
        if not path.exists():
            return cls()
        try:
            return cls.load(path)
        except (OSError, json.JSONDecodeError, ValueError, TypeError):
            return cls()
