"""Main Gaze + Gesture -> OS action controller."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math

from vision.bindings import ActionId, GestureBindings
from vision.config import VisionConfig
from vision.os_backend.base import MonitorInfo, OSBackend, WindowInfo
from vision.perception.gesture_engine import GestureEngine, GestureEventType, GestureUpdate
from vision.perception.tracker import HandObservation
from vision.snapping import SnapResult, WindowSnapper


@dataclass(frozen=True)
class ControlState:
    snap: SnapResult | None
    gesture: GestureUpdate
    paused: bool
    last_action: str
    last_action_time: float
    dragging_address: str | None = None


_DISCRETE_EVENTS = frozenset(
    {
        GestureEventType.PINCH_CLICK,
        GestureEventType.DOUBLE_PINCH,
        GestureEventType.PINCH_DRAG_START,
        GestureEventType.SWIPE_DOWN,
        GestureEventType.SWIPE_LEFT,
        GestureEventType.SWIPE_RIGHT,
        GestureEventType.CLOSE_HOLD,
        GestureEventType.TOGGLE_PAUSE,
    }
)


def clamp_window_to_monitor(
    x: float,
    y: float,
    win_w: int,
    win_h: int,
    mon: MonitorInfo,
    min_visible_px: int = 80,
) -> tuple[float, float]:
    """Keep a dragged window's titlebar and at least `min_visible_px` inside monitor bounds."""
    min_x = float(mon.x - max(0, win_w - min_visible_px))
    max_x = float(mon.x + max(0, mon.logical_width - min_visible_px))
    min_y = float(mon.y)
    max_y = float(mon.y + max(0, mon.logical_height - min_visible_px))
    return min(max(x, min_x), max_x), min(max(y, min_y), max_y)


class MouseYieldGuard:
    """Automatically yields OS cursor control when the user moves their physical mouse."""

    def __init__(self, move_threshold_px: float = 45.0, yield_seconds: float = 2.5) -> None:
        self.move_threshold_px = float(move_threshold_px)
        self.yield_seconds = float(yield_seconds)
        self._last_known_cursor: tuple[float, float] | None = None
        self._yield_until: float = -1.0

    def reset(self) -> None:
        self._last_known_cursor = None
        self._yield_until = -1.0

    def is_yielding(self, now: float) -> bool:
        return now < self._yield_until

    def should_move_cursor(
        self,
        current_cursor: tuple[float, float] | None,
        target_xy: tuple[int, int],
        now: float,
    ) -> bool:
        if current_cursor is not None and self._last_known_cursor is not None:
            dist = math.hypot(
                current_cursor[0] - self._last_known_cursor[0],
                current_cursor[1] - self._last_known_cursor[1],
            )
            if dist >= self.move_threshold_px:
                self._yield_until = now + self.yield_seconds
                self._last_known_cursor = (float(current_cursor[0]), float(current_cursor[1]))
                return False

        if now < self._yield_until:
            if current_cursor is not None:
                self._last_known_cursor = (float(current_cursor[0]), float(current_cursor[1]))
            return False

        self._last_known_cursor = (float(target_xy[0]), float(target_xy[1]))
        return True


class VisionController:
    """Combines snapped gaze target and customizable micro-gestures into OS actions."""

    def __init__(
        self,
        backend: OSBackend,
        config: VisionConfig,
        snapper: WindowSnapper | None = None,
        gesture_engine: GestureEngine | None = None,
        bindings: GestureBindings | None = None,
    ) -> None:
        self.backend = backend
        self.cfg = config
        self.snapper = snapper or WindowSnapper(
            snap_margin_px=config.snap_margin_px,
            hysteresis_ms=config.snap_hysteresis_ms,
        )
        self.bindings = bindings or GestureBindings.load_or_default(config.gesture_bindings_path)
        self.gesture_engine = gesture_engine or GestureEngine(
            config=config,
            onnx_path=config.gesturenet_onnx_path,
            bindings=self.bindings,
        )
        if self.gesture_engine.bindings is None:
            self.gesture_engine.bindings = self.bindings

        self.paused = False
        self.last_action = "Ready"
        self.last_action_time = 0.0
        self._last_autofocused_addr: str | None = None
        self._drag_window: WindowInfo | None = None
        self._drag_pos: tuple[float, float] = (0.0, 0.0)
        self._scroll_accum: float = 0.0

    def set_bindings(self, bindings: GestureBindings) -> None:
        """Hot-reload gesture bindings on both controller and gesture engine."""
        self.bindings = bindings
        self.gesture_engine.bindings = bindings

    def toggle_pause(self, timestamp: float) -> bool:
        self.paused = not self.paused
        if self.paused:
            self._drag_window = None
            self._scroll_accum = 0.0
            self.gesture_engine._stop_scroll_inertia()
        self.last_action = "PAUSED" if self.paused else "RESUMED"
        self.last_action_time = timestamp
        return self.paused

    def step(
        self,
        gaze_xy: tuple[float, float] | None,
        hand: HandObservation | None,
        windows: list[WindowInfo],
        timestamp: float,
        snap_override: SnapResult | None = None,
    ) -> ControlState:
        snap = (
            snap_override
            if snap_override is not None
            else (
                self.snapper.update(gaze_xy[0], gaze_xy[1], windows, timestamp)
                if gaze_xy is not None
                else None
            )
        )
        gesture = self.gesture_engine.update(hand, timestamp)
        action = self.bindings.get_action(gesture.gesture_id)

        if action == ActionId.TOGGLE_PAUSE and gesture.event in _DISCRETE_EVENTS:
            self.toggle_pause(timestamp)
            return ControlState(
                snap, gesture, self.paused, self.last_action, self.last_action_time, dragging_address=None
            )

        if self.paused:
            return ControlState(
                snap, gesture, self.paused, self.last_action, self.last_action_time, dragging_address=None
            )

        target_win = snap.window if snap is not None else None

        # Optional hands-free auto-focus after dwelling on an unfocused window (suppressed during drag)
        if (
            self._drag_window is None
            and self.cfg.auto_focus_on_gaze
            and snap is not None
            and target_win is not None
            and not target_win.focused
            and snap.dwell_ms >= self.cfg.auto_focus_dwell_ms
            and self._last_autofocused_addr != target_win.address
        ):
            self.backend.focus_window(target_win)
            self._last_autofocused_addr = target_win.address
            self._record(f"Auto-focus: {target_win.app_class or target_win.title}", timestamp)
        elif target_win is None or target_win.focused:
            self._last_autofocused_addr = None

        self._dispatch_action(action, gesture, snap, target_win, timestamp)

        dragging_addr = self._drag_window.address if self._drag_window is not None else None
        return ControlState(
            snap,
            gesture,
            self.paused,
            self.last_action,
            self.last_action_time,
            dragging_address=dragging_addr,
        )

    def _dispatch_action(
        self,
        action: ActionId,
        gesture: GestureUpdate,
        snap: SnapResult | None,
        target_win: WindowInfo | None,
        timestamp: float,
    ) -> None:
        ev = gesture.event
        if action == ActionId.MOVE_WINDOW:
            self._handle_move_window(ev, gesture, target_win, timestamp)
            return

        if action == ActionId.SCROLL:
            delta = gesture.scroll_delta
            if delta == 0 and ev == GestureEventType.PINCH_DRAG_MOVE:
                if self.cfg.scroll_inertia <= 0.0 and abs(gesture.drag_dy) < 0.0025:
                    self._scroll_accum = 0.0
                else:
                    self._scroll_accum += -gesture.drag_dy * self.cfg.scroll_sensitivity
                    delta = max(-5, min(5, int(self._scroll_accum)))
                    self._scroll_accum -= delta
            elif ev == GestureEventType.PINCH_DRAG_END:
                self._scroll_accum = 0.0
            if delta != 0:
                if target_win is not None:
                    if not target_win.focused:
                        self.backend.focus_window(target_win)
                    cur_pos = self.backend.get_cursor_position()
                    if cur_pos is None or not target_win.contains(cur_pos[0], cur_pos[1]):
                        cx, cy = target_win.center
                        self.backend.move_cursor(int(cx), int(cy))
                ok = self.backend.scroll(delta)
                if ok:
                    self._record(f"Scroll ({delta:+d})", timestamp)
                else:
                    self._record("Scroll failed (start ydotoold)", timestamp)
            return

        if ev not in _DISCRETE_EVENTS:
            return

        if action == ActionId.FOCUS_OR_CLICK:
            self._handle_pinch_click(snap, target_win, timestamp)
        elif action == ActionId.DOUBLE_CLICK:
            self._handle_double_pinch(snap, target_win, timestamp)
        elif action == ActionId.MINIMIZE_OR_RESTORE:
            if target_win is not None:
                self.backend.minimize_window(target_win)
                self._record(f"Minimize: {target_win.app_class or target_win.title}", timestamp)
            else:
                self.backend.restore_minimized()
                self._record("Restore minimized", timestamp)
        elif action == ActionId.TOGGLE_MAXIMIZE and target_win is not None:
            self.backend.toggle_maximize(target_win)
            self._record(f"Maximize: {target_win.app_class or target_win.title}", timestamp)
        elif action == ActionId.SNAP_LEFT and target_win is not None:
            self.backend.snap_window_half(target_win, "left")
            self._record(f"Snap Left: {target_win.app_class or target_win.title}", timestamp)
        elif action == ActionId.SNAP_RIGHT and target_win is not None:
            self.backend.snap_window_half(target_win, "right")
            self._record(f"Snap Right: {target_win.app_class or target_win.title}", timestamp)
        elif action == ActionId.CLOSE_WINDOW and target_win is not None:
            self.backend.close_window(target_win)
            self._record(f"Close: {target_win.app_class or target_win.title}", timestamp)
        elif action == ActionId.WORKSPACE_NEXT:
            self.backend.switch_workspace(+1)
            self._record("Workspace -> Next", timestamp)
        elif action == ActionId.WORKSPACE_PREV:
            self.backend.switch_workspace(-1)
            self._record("Workspace <- Prev", timestamp)

    def _handle_move_window(
        self,
        ev: GestureEventType,
        gesture: GestureUpdate,
        target_win: WindowInfo | None,
        timestamp: float,
    ) -> None:
        if ev == GestureEventType.PINCH_DRAG_START and target_win is not None:
            self._drag_window = target_win
            self.backend.focus_window(target_win)
            self._drag_pos = (float(target_win.x), float(target_win.y))
            self._record(f"Grab: {target_win.app_class or target_win.title}", timestamp)
        elif ev == GestureEventType.PINCH_DRAG_MOVE and self._drag_window is not None:
            mon = self.backend.get_primary_monitor()
            raw_nx = self._drag_pos[0] + gesture.drag_dx * mon.logical_width * self.cfg.drag_gain_x
            raw_ny = self._drag_pos[1] + gesture.drag_dy * mon.logical_height * self.cfg.drag_gain_y
            nx, ny = clamp_window_to_monitor(
                raw_nx, raw_ny, self._drag_window.width, self._drag_window.height, mon
            )
            ix, iy = int(round(nx)), int(round(ny))
            if ix != self._drag_window.x or iy != self._drag_window.y or not self._drag_window.floating:
                self.backend.move_window(self._drag_window, ix, iy)
            self._drag_pos = (nx, ny)
            self._drag_window = replace(self._drag_window, x=ix, y=iy, floating=True)
            self._record(f"Move: {self._drag_window.app_class or self._drag_window.title}", timestamp)
        elif ev == GestureEventType.PINCH_DRAG_END and self._drag_window is not None:
            self._record(f"Drop: {self._drag_window.app_class or self._drag_window.title}", timestamp)
            self._drag_window = None

    def _handle_pinch_click(
        self,
        snap: SnapResult | None,
        target_win: WindowInfo | None,
        timestamp: float,
    ) -> None:
        if target_win is not None and not target_win.focused:
            # First look+pinch on another window cleanly switches focus without misclicking inside it
            self.backend.focus_window(target_win)
            cx, cy = target_win.center
            self.backend.move_cursor(int(cx), int(cy))
            self._record(f"Focus: {target_win.app_class or target_win.title}", timestamp)
            return

        if snap is not None:
            self.backend.move_cursor(int(snap.snapped_x), int(snap.snapped_y))
            self.backend.click("left", double=False)
            self._record(f"Click ({int(snap.snapped_x)}, {int(snap.snapped_y)})", timestamp)

    def _handle_double_pinch(
        self,
        snap: SnapResult | None,
        target_win: WindowInfo | None,
        timestamp: float,
    ) -> None:
        if target_win is not None and not target_win.focused:
            self.backend.focus_window(target_win)
        if snap is not None:
            self.backend.move_cursor(int(snap.snapped_x), int(snap.snapped_y))
            self.backend.click("left", double=True)
            self._record(f"Open/Double-Click ({int(snap.snapped_x)}, {int(snap.snapped_y)})", timestamp)

    def _record(self, text: str, timestamp: float) -> None:
        self.last_action = text
        self.last_action_time = timestamp
