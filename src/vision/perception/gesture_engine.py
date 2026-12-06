"""Temporal micro-gesture engine with GestureNet ONNX classifier & safe relaxed-hand fallback."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
import math
from pathlib import Path

import numpy as np

from vision.bindings import GestureBindings, GestureId
from vision.config import VisionConfig
from vision.perception.tracker import HandObservation, extract_hand_feature_vector


GESTURE_CLASSES = ("idle_relaxed", "pinch", "fist_close", "open_palm", "peace")


class GestureEventType(str, Enum):
    NONE = "none"
    PINCH_CLICK = "pinch_click"
    DOUBLE_PINCH = "double_pinch"
    PINCH_DRAG_START = "pinch_drag_start"
    PINCH_DRAG_MOVE = "pinch_drag_move"
    PINCH_DRAG_END = "pinch_drag_end"
    PINCH_SCROLL = "pinch_scroll"
    PEACE_SCROLL = "peace_scroll"
    SWIPE_DOWN = "swipe_down"
    SWIPE_LEFT = "swipe_left"
    SWIPE_RIGHT = "swipe_right"
    CLOSE_HOLD = "close_hold"
    TOGGLE_PAUSE = "toggle_pause"


@dataclass(frozen=True)
class GestureUpdate:
    """Per-frame output of the temporal gesture engine."""

    event: GestureEventType = GestureEventType.NONE
    gesture_id: GestureId | None = None
    scroll_delta: int = 0
    drag_dx: float = 0.0
    drag_dy: float = 0.0
    is_pinching: bool = False
    is_dragging: bool = False
    close_progress: float = 0.0  # [0..1] safety hold progress for closing a window
    pause_progress: float = 0.0  # [0..1] safety hold progress for pause toggle
    label: str = "idle"


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits)
    exps = np.exp(z)
    return exps / np.sum(exps)


class GestureEngine:
    """Recognizes intentional micro-gestures while rejecting relaxed/casual hand poses.

    Uses `models/gesturenet.onnx` (5-class classifier over 78-d hand features with EMA
    smoothing and strict confidence gating) when present, falling back to strict geometric
    checks (`is_tight_fist`) so a relaxed hand never triggers window close.
    """

    def __init__(
        self,
        config: VisionConfig,
        onnx_path: Path | None = None,
        bindings: GestureBindings | None = None,
    ) -> None:
        self.cfg = config
        self.bindings = bindings
        self._session = None
        self._input_name = "hand_features"
        if onnx_path is not None and onnx_path.exists():
            import onnxruntime as ort

            self._session = ort.InferenceSession(
                str(onnx_path),
                providers=["CPUExecutionProvider"],
            )
            self._input_name = self._session.get_inputs()[0].name

        self._history: deque[tuple[float, HandObservation]] = deque(maxlen=24)
        self._ema_probs: np.ndarray | None = None

        # Pinch / drag / double-pinch state
        self._pinching = False
        self._pinch_candidate_t: float | None = None
        self._pinch_start_t = 0.0
        self._pinch_start_xy = (0.0, 0.0)
        self._pinch_last_xy = (0.0, 0.0)
        self._pinch_dragging = False
        self._drag_release_start_t: float | None = None
        self._hand_lost_since_t: float | None = None
        self._smooth_drag_dx = 0.0
        self._smooth_drag_dy = 0.0
        self._pending_single_pinch_t: float | None = None

        # Peace scroll / pause hold states & fist safety hold
        self._fist_start_t: float | None = None
        self._peace_start_t: float | None = None
        self._peace_start_y = 0.0
        self._peace_last_y = 0.0
        self._peace_scrolling = False
        self._scroll_accum = 0.0
        self._last_action_t: float = -10.0
        self._last_open_palm_t: float = -10.0

    @property
    def has_neural_model(self) -> bool:
        return self._session is not None

    def _is_enabled(self, gid: GestureId) -> bool:
        if self.bindings is None:
            return True
        return self.bindings.is_enabled(gid)

    def reset(self) -> None:
        self._history.clear()
        self._ema_probs = None
        self._pinching = False
        self._pinch_candidate_t = None
        self._pinch_dragging = False
        self._drag_release_start_t = None
        self._hand_lost_since_t = None
        self._smooth_drag_dx = 0.0
        self._smooth_drag_dy = 0.0
        self._pending_single_pinch_t = None
        self._fist_start_t = None
        self._peace_start_t = None
        self._peace_scrolling = False
        self._scroll_accum = 0.0
        self._last_open_palm_t = -10.0

    def _in_cooldown(self, ts: float) -> bool:
        return (ts - self._last_action_t) * 1000.0 < self.cfg.gesture_cooldown_ms

    def _predict_probs(self, hand: HandObservation) -> np.ndarray | None:
        if self._session is None:
            return None
        feat = extract_hand_feature_vector(hand)[None, :]
        logits = np.asarray(self._session.run(None, {self._input_name: feat})[0][0], dtype=np.float32)
        probs = _softmax(logits)
        if self._ema_probs is None:
            self._ema_probs = probs
        else:
            self._ema_probs = 0.55 * probs + 0.45 * self._ema_probs
        return self._ema_probs

    def update(self, hand: HandObservation | None, timestamp: float) -> GestureUpdate:
        click_enabled = self._is_enabled(GestureId.PINCH_CLICK)
        double_pinch_enabled = self._is_enabled(GestureId.DOUBLE_PINCH)
        drag_enabled = self._is_enabled(GestureId.PINCH_DRAG)
        any_pinch_enabled = click_enabled or double_pinch_enabled or drag_enabled
        peace_scroll_enabled = self._is_enabled(GestureId.PEACE_SCROLL)
        peace_hold_enabled = self._is_enabled(GestureId.PEACE_HOLD)
        fist_enabled = self._is_enabled(GestureId.FIST_HOLD)

        # Flush deferred single pinch if double-pinch window expired
        if (
            self._pending_single_pinch_t is not None
            and (timestamp - self._pending_single_pinch_t) * 1000.0
            >= self.cfg.double_pinch_window_ms
        ):
            self._pending_single_pinch_t = None
            if click_enabled:
                return GestureUpdate(
                    event=GestureEventType.PINCH_CLICK,
                    gesture_id=GestureId.PINCH_CLICK,
                    is_pinching=self._pinching,
                    label="pinch_click",
                )

        if hand is None:
            self._ema_probs = None
            self._pinch_candidate_t = None
            self._fist_start_t = None
            self._peace_start_t = None
            self._peace_scrolling = False
            self._last_open_palm_t = -10.0
            if self._pinch_dragging:
                if self._hand_lost_since_t is None:
                    self._hand_lost_since_t = timestamp
                lost_ms = (timestamp - self._hand_lost_since_t) * 1000.0
                if lost_ms < self.cfg.drag_hand_loss_grace_ms:
                    return GestureUpdate(
                        is_pinching=True,
                        is_dragging=True,
                        label="pinch_drag_hold",
                    )
                self._pinching = False
                self._pinch_dragging = False
                self._drag_release_start_t = None
                self._hand_lost_since_t = None
                self._smooth_drag_dx = 0.0
                self._smooth_drag_dy = 0.0
                return GestureUpdate(
                    event=GestureEventType.PINCH_DRAG_END,
                    gesture_id=GestureId.PINCH_DRAG,
                    label="pinch_drag_end",
                )
            self._pinching = False
            self._drag_release_start_t = None
            self._hand_lost_since_t = None
            return GestureUpdate(label="no_hand")

        if self._hand_lost_since_t is not None:
            self._hand_lost_since_t = None
            self._pinch_last_xy = hand.pinch_midpoint
            self._smooth_drag_dx = 0.0
            self._smooth_drag_dy = 0.0

        self._history.append((timestamp, hand))
        probs = self._predict_probs(hand)

        idx, mid, ring, pinky = hand.fingers_extended
        geom_peace = idx and mid and (not ring) and (not pinky) and hand.pinch_ratio > 0.42
        geom_fist = hand.is_tight_fist
        geom_open_palm = (
            (sum(hand.fingers_extended) >= 3)
            and (not geom_fist)
            and (not geom_peace)
            and (hand.pinch_ratio > 0.42)
        )
        gap_ok = (hand.thumb_index_gap_cm is None) or (hand.thumb_index_gap_cm <= self.cfg.pinch_max_gap_cm)
        strong_3d_pinch = (
            (hand.thumb_index_gap_cm is not None)
            and (hand.thumb_index_gap_cm <= self.cfg.pinch_max_gap_cm * 0.90)
            and (hand.pinch_ratio <= self.cfg.pinch_ratio_enter)
            and (not geom_fist)
            and (not geom_peace)
        )

        p_pinch_val: float | None = None
        if probs is not None:
            p_idle, p_pinch, p_fist, p_palm, p_peace = [float(x) for x in probs]
            p_pinch_val = p_pinch
            is_peace = geom_peace or (p_peace >= 0.75 and not geom_fist)
            is_fist = geom_fist or (p_fist >= 0.88 and p_idle < 0.20)
            is_open_palm = geom_open_palm or (p_palm >= 0.55 and not is_fist and not is_peace)
            if is_open_palm:
                self._last_open_palm_t = timestamp
            recent_open_palm = is_open_palm or ((timestamp - self._last_open_palm_t) <= 0.15)

            neural_pinch_ok = (
                p_pinch >= self.cfg.pinch_neural_enter_prob
                and p_idle < 0.45
                and p_fist < 0.30
                and p_palm < 0.45
                and p_peace < 0.45
            )
            pinch_allowed = gap_ok and (not is_fist) and (not is_peace) and (strong_3d_pinch or neural_pinch_ok)
            if (
                p_idle >= 0.55
                and not self._pinching
                and not is_peace
                and not is_fist
                and not strong_3d_pinch
                and not recent_open_palm
            ):
                self._pinch_candidate_t = None
                self._fist_start_t = None
                self._peace_start_t = None
                self._peace_scrolling = False
                return GestureUpdate(label=f"idle({p_idle:.2f})")
        else:
            is_peace = geom_peace and hand.pinch_ratio > 0.50
            is_fist = geom_fist
            is_open_palm = geom_open_palm
            if is_open_palm:
                self._last_open_palm_t = timestamp
            recent_open_palm = is_open_palm or ((timestamp - self._last_open_palm_t) <= 0.15)
            pinch_allowed = gap_ok and (not is_fist) and (not is_peace)

        # 1. Peace sign: move up/down -> scroll; hold steady -> toggle pause
        if is_peace and not self._pinching and (peace_scroll_enabled or peace_hold_enabled):
            self._pinch_candidate_t = None
            self._fist_start_t = None
            cur_y = float(hand.palm_center_xy[1])
            if self._peace_start_t is None:
                self._peace_start_t = timestamp
                self._peace_start_y = cur_y
                self._peace_last_y = cur_y
                self._peace_scrolling = False
                self._scroll_accum = 0.0

            if peace_scroll_enabled and abs(cur_y - self._peace_start_y) >= self.cfg.peace_scroll_threshold:
                self._peace_scrolling = True

            if self._peace_scrolling and peace_scroll_enabled:
                dy_step = cur_y - self._peace_last_y
                self._peace_last_y = cur_y
                self._scroll_accum += -dy_step * self.cfg.scroll_sensitivity
                ticks = int(self._scroll_accum)
                if ticks != 0:
                    self._scroll_accum -= ticks
                    return GestureUpdate(
                        event=GestureEventType.PEACE_SCROLL,
                        gesture_id=GestureId.PEACE_SCROLL,
                        scroll_delta=ticks,
                        label="peace_scroll",
                    )
                return GestureUpdate(label="peace_scroll")

            if peace_hold_enabled:
                hold_ms = (timestamp - self._peace_start_t) * 1000.0
                pause_ms = max(1.0, self.cfg.pause_hold_ms)
                prog = min(1.0, hold_ms / pause_ms)
                if hold_ms >= pause_ms and not self._in_cooldown(timestamp):
                    self._peace_start_t = None
                    self._peace_scrolling = False
                    self._last_action_t = timestamp
                    return GestureUpdate(
                        event=GestureEventType.TOGGLE_PAUSE,
                        gesture_id=GestureId.PEACE_HOLD,
                        pause_progress=1.0,
                        label="toggle_pause",
                    )
                return GestureUpdate(pause_progress=prog, label="hold_pause")
            return GestureUpdate(label="peace")
        else:
            self._peace_start_t = None
            self._peace_scrolling = False

        # 2. Pinch state machine (click, double-click, hand-driven window drag)
        if not self._pinching:
            if (
                any_pinch_enabled
                and pinch_allowed
                and not self._in_cooldown(timestamp)
                and hand.pinch_ratio <= self.cfg.pinch_ratio_enter
            ):
                if self._pinch_candidate_t is None:
                    self._pinch_candidate_t = timestamp
                if (timestamp - self._pinch_candidate_t) * 1000.0 >= self.cfg.pinch_enter_hold_ms:
                    self._pinch_candidate_t = None
                    self._pinching = True
                    self._pinch_start_t = timestamp
                    self._pinch_start_xy = hand.pinch_midpoint
                    self._pinch_last_xy = hand.pinch_midpoint
                    self._pinch_dragging = False
                    self._drag_release_start_t = None
                    self._hand_lost_since_t = None
                    self._smooth_drag_dx = 0.0
                    self._smooth_drag_dy = 0.0
                    self._fist_start_t = None
                    return GestureUpdate(is_pinching=True, label="pinch_down")
                self._fist_start_t = None
                return GestureUpdate(label="pinch_arming")
            else:
                self._pinch_candidate_t = None

        if self._pinching:
            if self._pinch_dragging:
                if p_pinch_val is not None:
                    is_released = (
                        hand.pinch_ratio >= self.cfg.pinch_drag_exit_ratio and p_pinch_val < 0.45
                    ) or hand.pinch_ratio >= 0.78
                else:
                    is_released = hand.pinch_ratio >= self.cfg.pinch_drag_exit_ratio

                if is_released:
                    if self._drag_release_start_t is None:
                        self._drag_release_start_t = timestamp
                    rel_ms = (timestamp - self._drag_release_start_t) * 1000.0
                    if rel_ms >= self.cfg.pinch_release_grace_ms:
                        self._pinching = False
                        self._pinch_dragging = False
                        self._drag_release_start_t = None
                        self._hand_lost_since_t = None
                        self._smooth_drag_dx = 0.0
                        self._smooth_drag_dy = 0.0
                        return GestureUpdate(
                            event=GestureEventType.PINCH_DRAG_END,
                            gesture_id=GestureId.PINCH_DRAG,
                            label="pinch_drag_end",
                        )
                    return GestureUpdate(
                        is_pinching=True,
                        is_dragging=True,
                        label="pinch_drag_hold",
                    )
                self._drag_release_start_t = None
            elif hand.pinch_ratio >= self.cfg.pinch_ratio_exit:
                self._pinching = False
                duration_ms = (timestamp - self._pinch_start_t) * 1000.0
                if duration_ms < 450.0:
                    if not double_pinch_enabled:
                        self._pending_single_pinch_t = None
                        if click_enabled:
                            return GestureUpdate(
                                event=GestureEventType.PINCH_CLICK,
                                gesture_id=GestureId.PINCH_CLICK,
                                label="pinch_click",
                            )
                        return GestureUpdate(label="pinch_up")
                    if (
                        self._pending_single_pinch_t is not None
                        and (timestamp - self._pending_single_pinch_t) * 1000.0
                        < self.cfg.double_pinch_window_ms
                    ):
                        self._pending_single_pinch_t = None
                        self._last_action_t = timestamp
                        return GestureUpdate(
                            event=GestureEventType.DOUBLE_PINCH,
                            gesture_id=GestureId.DOUBLE_PINCH,
                            label="double_pinch",
                        )
                    if click_enabled or double_pinch_enabled:
                        self._pending_single_pinch_t = timestamp
                return GestureUpdate(label="pinch_up")

            cur_xy = hand.pinch_midpoint
            dist_total = math.hypot(cur_xy[0] - self._pinch_start_xy[0], cur_xy[1] - self._pinch_start_xy[1])
            hold_ms = (timestamp - self._pinch_start_t) * 1000.0
            dx_step = float(cur_xy[0] - self._pinch_last_xy[0])
            dy_step = float(cur_xy[1] - self._pinch_last_xy[1])
            self._pinch_last_xy = cur_xy

            if (
                drag_enabled
                and not self._pinch_dragging
                and (dist_total >= self.cfg.pinch_drag_threshold or hold_ms >= self.cfg.pinch_drag_hold_ms)
            ):
                self._pinch_dragging = True
                self._drag_release_start_t = None
                self._pending_single_pinch_t = None
                self._smooth_drag_dx = dx_step
                self._smooth_drag_dy = dy_step
                return GestureUpdate(
                    event=GestureEventType.PINCH_DRAG_START,
                    gesture_id=GestureId.PINCH_DRAG,
                    drag_dx=dx_step,
                    drag_dy=dy_step,
                    is_pinching=True,
                    is_dragging=True,
                    label="pinch_drag_start",
                )

            if self._pinch_dragging:
                self._smooth_drag_dx = 0.65 * dx_step + 0.35 * self._smooth_drag_dx
                self._smooth_drag_dy = 0.65 * dy_step + 0.35 * self._smooth_drag_dy
                return GestureUpdate(
                    event=GestureEventType.PINCH_DRAG_MOVE,
                    gesture_id=GestureId.PINCH_DRAG,
                    drag_dx=self._smooth_drag_dx,
                    drag_dy=self._smooth_drag_dy,
                    is_pinching=True,
                    is_dragging=True,
                    label="pinch_drag",
                )
            return GestureUpdate(is_pinching=True, label="pinch_hold")

        # 3. Closed fist safety hold -> bound action (default close window)
        if is_fist and fist_enabled:
            if self._fist_start_t is None:
                self._fist_start_t = timestamp
            hold_ms = (timestamp - self._fist_start_t) * 1000.0
            prog = min(1.0, hold_ms / self.cfg.close_hold_ms)
            if hold_ms >= self.cfg.close_hold_ms and not self._in_cooldown(timestamp):
                self._fist_start_t = None
                self._last_action_t = timestamp
                return GestureUpdate(
                    event=GestureEventType.CLOSE_HOLD,
                    gesture_id=GestureId.FIST_HOLD,
                    close_progress=1.0,
                    label="close_window",
                )
            return GestureUpdate(close_progress=prog, label="close_hold")
        else:
            self._fist_start_t = None

        # 4. Crisp open-palm swipes (down / left / right -> customizable actions)
        if recent_open_palm and not self._in_cooldown(timestamp) and len(self._history) >= 4:
            swipe_event = self._detect_palm_swipe(timestamp)
            if swipe_event != GestureEventType.NONE:
                swipe_gid = {
                    GestureEventType.SWIPE_DOWN: GestureId.PALM_SWIPE_DOWN,
                    GestureEventType.SWIPE_LEFT: GestureId.PALM_SWIPE_LEFT,
                    GestureEventType.SWIPE_RIGHT: GestureId.PALM_SWIPE_RIGHT,
                }.get(swipe_event)
                if swipe_gid is not None and self._is_enabled(swipe_gid):
                    self._last_action_t = timestamp
                    self._last_open_palm_t = -10.0
                    self._history.clear()
                    return GestureUpdate(event=swipe_event, gesture_id=swipe_gid, label=swipe_event.value)

        return GestureUpdate(label="open_palm" if is_open_palm else "idle")

    def _detect_palm_swipe(self, now: float) -> GestureEventType:
        cur_hand = self._history[-1][1]
        best_event = GestureEventType.NONE
        best_score = 0.0

        for ref_t, ref_hand in self._history:
            dt = now - ref_t
            if dt < 0.05 or dt > 0.26:
                continue
            dx = cur_hand.palm_center_xy[0] - ref_hand.palm_center_xy[0]
            dy = cur_hand.palm_center_xy[1] - ref_hand.palm_center_xy[1]
            vx = dx / dt
            vy = dy / dt

            if (
                dy >= self.cfg.swipe_min_displacement
                and vy >= self.cfg.swipe_down_velocity
                and abs(vy) > abs(vx) * 1.25
                and vy > best_score
            ):
                best_score = vy
                best_event = GestureEventType.SWIPE_DOWN
            elif (
                abs(dx) >= self.cfg.swipe_min_displacement
                and abs(vx) >= self.cfg.swipe_side_velocity
                and abs(vx) > abs(vy) * 1.25
                and abs(vx) > best_score
            ):
                best_score = abs(vx)
                best_event = GestureEventType.SWIPE_RIGHT if vx > 0 else GestureEventType.SWIPE_LEFT

        return best_event
