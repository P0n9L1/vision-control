"""Customizable cross-platform gesture-to-action bindings."""

from __future__ import annotations

from enum import Enum
import json
from pathlib import Path


class GestureId(str, Enum):
    """Logical user micro-gestures emitted by GestureEngine."""

    PINCH_CLICK = "pinch_click"
    DOUBLE_PINCH = "double_pinch"
    PINCH_DRAG = "pinch_drag"
    PEACE_SCROLL = "peace_scroll"
    PEACE_HOLD = "peace_hold"
    FIST_HOLD = "fist_hold"
    PALM_SWIPE_DOWN = "palm_swipe_down"
    PALM_SWIPE_LEFT = "palm_swipe_left"
    PALM_SWIPE_RIGHT = "palm_swipe_right"


class ActionId(str, Enum):
    """Cross-platform OS actions (Windows-first + optional workspace actions)."""

    NONE = "none"
    FOCUS_OR_CLICK = "focus_or_click"
    DOUBLE_CLICK = "double_click"
    MOVE_WINDOW = "move_window"
    SCROLL = "scroll"
    MINIMIZE_OR_RESTORE = "minimize_or_restore"
    TOGGLE_MAXIMIZE = "toggle_maximize"
    SNAP_LEFT = "snap_left"
    SNAP_RIGHT = "snap_right"
    CLOSE_WINDOW = "close_window"
    TOGGLE_PAUSE = "toggle_pause"
    WORKSPACE_NEXT = "workspace_next"
    WORKSPACE_PREV = "workspace_prev"


DEFAULT_GESTURE_BINDINGS: dict[GestureId, ActionId] = {
    GestureId.PINCH_CLICK: ActionId.FOCUS_OR_CLICK,
    GestureId.DOUBLE_PINCH: ActionId.DOUBLE_CLICK,
    GestureId.PINCH_DRAG: ActionId.MOVE_WINDOW,
    GestureId.PEACE_SCROLL: ActionId.SCROLL,
    GestureId.PEACE_HOLD: ActionId.TOGGLE_PAUSE,
    GestureId.FIST_HOLD: ActionId.CLOSE_WINDOW,
    GestureId.PALM_SWIPE_DOWN: ActionId.MINIMIZE_OR_RESTORE,
    GestureId.PALM_SWIPE_LEFT: ActionId.SNAP_LEFT,
    GestureId.PALM_SWIPE_RIGHT: ActionId.SNAP_RIGHT,
}

HYPRLAND_GESTURE_BINDINGS: dict[GestureId, ActionId] = {
    **DEFAULT_GESTURE_BINDINGS,
    GestureId.PALM_SWIPE_LEFT: ActionId.WORKSPACE_PREV,
    GestureId.PALM_SWIPE_RIGHT: ActionId.WORKSPACE_NEXT,
}

GESTURE_DESCRIPTIONS: dict[GestureId, str] = {
    GestureId.PINCH_CLICK: "Quick thumb+index pinch release",
    GestureId.DOUBLE_PINCH: "Two quick pinches in sequence",
    GestureId.PINCH_DRAG: "Hold pinch + move hand",
    GestureId.PEACE_SCROLL: "V-sign + move hand up/down",
    GestureId.PEACE_HOLD: "Hold steady V-sign (~0.9s)",
    GestureId.FIST_HOLD: "Hold tight closed fist (~0.85s)",
    GestureId.PALM_SWIPE_DOWN: "Open palm crisp swipe down",
    GestureId.PALM_SWIPE_LEFT: "Open palm crisp swipe left",
    GestureId.PALM_SWIPE_RIGHT: "Open palm crisp swipe right",
}

ACTION_DESCRIPTIONS: dict[ActionId, str] = {
    ActionId.NONE: "Disabled (no action)",
    ActionId.FOCUS_OR_CLICK: "Focus looked window (or left-click if already active)",
    ActionId.DOUBLE_CLICK: "Focus looked window and double-click",
    ActionId.MOVE_WINDOW: "Grab looked window and move it with hand",
    ActionId.SCROLL: "Vertical scroll inside looked window",
    ActionId.MINIMIZE_OR_RESTORE: "Minimize looked window (or restore on empty desktop)",
    ActionId.TOGGLE_MAXIMIZE: "Toggle maximize / fullscreen on looked window",
    ActionId.SNAP_LEFT: "Toggle snap looked window to left half of screen",
    ActionId.SNAP_RIGHT: "Toggle snap looked window to right half of screen",
    ActionId.CLOSE_WINDOW: "Close looked window",
    ActionId.TOGGLE_PAUSE: "Pause / resume Vision control",
    ActionId.WORKSPACE_NEXT: "Switch to next workspace (Linux/Hyprland)",
    ActionId.WORKSPACE_PREV: "Switch to previous workspace (Linux/Hyprland)",
}


class GestureBindings:
    """Mutable, JSON-persisted mapping from logical gestures to OS actions."""

    def __init__(self, mapping: dict[GestureId, ActionId] | None = None) -> None:
        self._map: dict[GestureId, ActionId] = dict(DEFAULT_GESTURE_BINDINGS)
        if mapping:
            for g, a in mapping.items():
                self._map[GestureId(g)] = ActionId(a)

    @property
    def mapping(self) -> dict[GestureId, ActionId]:
        return dict(self._map)

    def get_action(self, gesture: GestureId | None) -> ActionId:
        if gesture is None:
            return ActionId.NONE
        return self._map.get(gesture, ActionId.NONE)

    def set_binding(self, gesture: str | GestureId, action: str | ActionId) -> None:
        try:
            g_id = GestureId(gesture)
        except ValueError as exc:
            valid_g = ", ".join(g.value for g in GestureId)
            raise ValueError(f"Unknown gesture '{gesture}'. Valid gestures: {valid_g}") from exc
        try:
            a_id = ActionId(action)
        except ValueError as exc:
            valid_a = ", ".join(a.value for a in ActionId)
            raise ValueError(f"Unknown action '{action}'. Valid actions: {valid_a}") from exc
        self._map[g_id] = a_id

    def reset_defaults(self) -> None:
        self._map = dict(DEFAULT_GESTURE_BINDINGS)

    def disable(self, gesture: str | GestureId) -> None:
        """Disable a single gesture by mapping it to ActionId.NONE."""
        self.set_binding(gesture, ActionId.NONE)

    def disable_all(self) -> None:
        """Disable all gestures (useful when starting paused / configuring)."""
        self._map = {g: ActionId.NONE for g in GestureId}

    def is_enabled(self, gesture: GestureId) -> bool:
        """Return True if the gesture has a non-NONE action bound."""
        return self._map.get(gesture, ActionId.NONE) != ActionId.NONE

    def apply_preset(self, name: str) -> None:
        """Apply a built-in binding preset ('windows' or 'hyprland')."""
        norm = name.strip().lower()
        if norm == "windows":
            self._map = dict(DEFAULT_GESTURE_BINDINGS)
        elif norm == "hyprland":
            self._map = dict(HYPRLAND_GESTURE_BINDINGS)
        else:
            raise ValueError(f"Unknown preset '{name}'. Valid presets: windows, hyprland")

    def to_dict(self) -> dict[str, str]:
        return {g.value: self._map[g].value for g in GestureId}

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "bindings": self.to_dict()}
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> GestureBindings:
        raw = json.loads(path.read_text(encoding="utf-8"))
        entries = raw.get("bindings", raw) if isinstance(raw, dict) else {}
        parsed: dict[GestureId, ActionId] = {}
        for k, v in entries.items():
            try:
                parsed[GestureId(k)] = ActionId(v)
            except ValueError:
                continue
        return cls(parsed)

    @classmethod
    def load_or_default(cls, path: Path) -> GestureBindings:
        if not path.exists():
            return cls()
        try:
            return cls.load(path)
        except (OSError, json.JSONDecodeError, ValueError):
            return cls()
