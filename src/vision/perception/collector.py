"""Interactive dataset collectors for personal GazeNet fine-tuning and GestureNet."""

from __future__ import annotations

import math
from pathlib import Path
import shutil
import time
from typing import Any

import cv2
import numpy as np

from vision.config import VisionConfig
from vision.os_backend.base import MonitorInfo, OSBackend
from vision.perception.gaze_model import GazeEstimator, build_personal_meta_v2
from vision.perception.gesture_engine import GESTURE_CLASSES
from vision.perception.tracker import (
    FACE_PATCH_SIZE,
    MediaPipeTracker,
    extract_hand_feature_vector,
)


POSTURE_PROMPTS: tuple[str, ...] = (
    "Posture 1: Sit naturally (center, normal height & distance)",
    "Posture 2: Lean ~10cm CLOSER to monitor",
    "Posture 3: Lean ~10cm BACK in chair",
    "Posture 4: Shift head ~8cm LEFT or RIGHT",
    "Posture 5: Sit HIGHER / straight upright (~8-10cm UP)",
    "Posture 6: Sit LOWER / slouched down (~8-10cm DOWN)",
)


def _build_snake_24_points(width: int, height: int) -> list[tuple[int, int]]:
    """Return 24 centers of the 6x4 zone grid in boustrophedon (snake) order."""
    cols, rows = 6, 4
    pts: list[tuple[int, int]] = []
    for r in range(rows):
        col_iter = range(cols) if r % 2 == 0 else range(cols - 1, -1, -1)
        cy = int(round(((r + 0.5) / float(rows)) * height))
        for c in col_iter:
            cx = int(round(((c + 0.5) / float(cols)) * width))
            pts.append((cx, cy))
    return pts


def _build_head_sweep_9_points(width: int, height: int) -> list[tuple[int, int]]:
    """Return 9 anchor points (center first, then 8 outer 3x3 points clockwise) for head-motion sweeps."""
    norm_pts = (
        (0.50, 0.50),
        (0.10, 0.12),
        (0.50, 0.12),
        (0.90, 0.12),
        (0.90, 0.50),
        (0.90, 0.88),
        (0.50, 0.88),
        (0.10, 0.88),
        (0.10, 0.50),
    )
    return [(int(round(fx * width)), int(round(fy * height))) for fx, fy in norm_pts]


def _run_prep_card(
    win_name: str,
    cap: cv2.VideoCapture,
    config: VisionConfig,
    w: int,
    h: int,
    title: str,
    subtitle: str,
    duration: float = 4.0,
) -> bool:
    """Display a 4s camera preview instruction card; return False if user aborts."""
    prep_start = time.monotonic()
    while True:
        rem = duration - (time.monotonic() - prep_start)
        if rem <= 0.0:
            return True
        ok, frame = cap.read()
        if not ok:
            continue
        if config.mirror_camera:
            frame = cv2.flip(frame, 1)

        canvas = np.full((h, w, 3), (16, 18, 24), dtype=np.uint8)
        pw, ph = min(640, w - 80), min(360, h - 220)
        if pw > 80 and ph > 60:
            thumb = cv2.resize(frame, (pw, ph))
            px0 = (w - pw) // 2
            py0 = max(140, (h - ph) // 2 + 20)
            canvas[py0 : py0 + ph, px0 : px0 + pw] = thumb
            cv2.rectangle(canvas, (px0, py0), (px0 + pw, py0 + ph), (80, 180, 220), 2)

        cv2.putText(
            canvas,
            f"{title} | Starting in {rem:.1f}s (SPACE=start, ESC=stop & save)",
            (60, 74),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.80,
            (120, 235, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            subtitle,
            (60, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.82,
            (110, 250, 170),
            2,
            cv2.LINE_AA,
        )
        cv2.imshow(win_name, canvas)
        key = cv2.waitKey(1) & 0xFF
        if key == 32 or key in (10, 13):  # SPACE or Enter
            return True
        if key in (27, ord("q")):
            return False


def _fullscreen_window(win_name: str, canvas: np.ndarray, backend: OSBackend | None = None) -> None:
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.imshow(win_name, canvas)
    cv2.waitKey(30)
    cv2.setWindowProperty(win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    cv2.waitKey(30)
    if backend is not None:
        backend.ensure_fullscreen_by_title(win_name)
        cv2.waitKey(60)


def _smooth_pursuit_point(t: float, total_s: float, width: int, height: int) -> tuple[int, int, str]:
    """Generate smooth pursuit trajectory covering edges, diagonals, and center."""
    margin_x = width * 0.06
    margin_y = height * 0.06
    span_x = width - 2 * margin_x
    span_y = height - 2 * margin_y
    u = min(max(t / max(total_s, 1e-3), 0.0), 1.0)

    # 6 smooth phases across 45s
    if u < 0.25:
        # 3 horizontal sweeps (top, mid, bottom)
        k = u / 0.25
        row = min(2, int(k * 3))
        local = (k * 3) - row
        s = 0.5 - 0.5 * math.cos(math.pi * local)
        if row % 2 == 1:
            s = 1.0 - s
        x = margin_x + s * span_x
        y = margin_y + (row / 2.0) * span_y
        label = "Horizontal sweep"
    elif u < 0.50:
        # 3 vertical sweeps (left, mid, right)
        k = (u - 0.25) / 0.25
        col = min(2, int(k * 3))
        local = (k * 3) - col
        s = 0.5 - 0.5 * math.cos(math.pi * local)
        if col % 2 == 1:
            s = 1.0 - s
        x = margin_x + (col / 2.0) * span_x
        y = margin_y + s * span_y
        label = "Vertical sweep"
    elif u < 0.72:
        # Perimeter + diagonals
        k = (u - 0.50) / 0.22
        ang = k * 2.0 * math.pi
        x = width * 0.5 + math.cos(ang) * (span_x * 0.48)
        y = height * 0.5 + math.sin(ang) * (span_y * 0.48)
        label = "Outer perimeter loop"
    else:
        # Lissajous / figure-8 across full interior
        k = (u - 0.72) / 0.28
        ang = k * 4.0 * math.pi
        x = width * 0.5 + math.sin(ang) * (span_x * 0.46)
        y = height * 0.5 + math.sin(2.0 * ang) * (span_y * 0.45)
        label = "Figure-8 sweep"

    return int(round(x)), int(round(y)), label


def collect_personal_gaze_dataset(
    cap: cv2.VideoCapture,
    tracker: MediaPipeTracker,
    gaze_estimator: GazeEstimator,
    monitor: MonitorInfo,
    config: VisionConfig,
    backend: OSBackend | None = None,
    pursuit_seconds: float = 20.0,
    sessions: int = 1,
    append: bool = False,
    samples_per_dot: int = 14,
    settle_seconds: float = 0.55,
    head_sweep: bool = False,
    head_sweep_seconds: float = 5.0,
    out_path: Path | None = None,
    extra_fields: dict[str, Any] | None = None,
) -> Path | None:
    """Collect multi-pose 1080p personal gaze dataset (24 6x4 dots + pursuit + optional head-sweep) into v2 .npz."""
    win_name = "Vision Calibration & Data Collector (ESC to cancel)"
    w, h = monitor.logical_width, monitor.logical_height
    grid = _build_snake_24_points(w, h)
    target_path = out_path if out_path is not None else config.personal_gaze_data_path

    eye_a_list: list[np.ndarray] = []
    eye_b_list: list[np.ndarray] = []
    face_list: list[np.ndarray] = []
    meta_list: list[np.ndarray] = []
    target_list: list[tuple[float, float]] = []
    stage_list: list[int] = []
    session_list: list[int] = []
    base_session_id = 0

    if append and target_path.exists():
        with np.load(target_path, allow_pickle=False) as prev:
            is_v2 = (
                int(prev["schema_version"]) >= 2
                if "schema_version" in prev.files
                else False
            )
            has_fields = (
                is_v2
                and "face" in prev.files
                and "session_ids" in prev.files
                and prev["meta"].ndim == 2
                and prev["meta"].shape[1] == 14
            )
            if has_fields:
                eye_a_list = list(prev["eye_a"])
                eye_b_list = list(prev["eye_b"])
                face_list = list(prev["face"])
                meta_list = list(prev["meta"])
                target_list = [tuple(map(float, row)) for row in prev["target_xy"]]
                stage_list = prev["stage_ids"].astype(int).tolist()
                session_list = prev["session_ids"].astype(int).tolist()
                if session_list:
                    base_session_id = max(session_list) + 1
            else:
                backup_path = target_path.with_name("personal_gaze_v1_backup.npz")
                target_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(target_path, backup_path)

    def _record_sample(face, tx_px: int, ty_px: int, stage_id: int, sess_id: int) -> None:
        pred = gaze_estimator.predict(face)
        feat = build_personal_meta_v2(face, pred)
        f_patch = (
            face.face_patch.copy()
            if face.face_patch is not None
            else np.zeros((FACE_PATCH_SIZE, FACE_PATCH_SIZE), dtype=np.uint8)
        )
        eye_a_list.append(face.eye_a_patch.copy())
        eye_b_list.append(face.eye_b_patch.copy())
        face_list.append(f_patch)
        meta_list.append(feat)
        target_list.append((tx_px / float(w), ty_px / float(h)))
        stage_list.append(stage_id)
        session_list.append(sess_id)

    def _draw_dot_canvas(
        tx_px: int,
        ty_px: int,
        face,
        ready: bool,
        settle_frac: float,
        rec_frac: float,
        footer: str,
    ) -> np.ndarray:
        canvas = np.full((h, w, 3), (16, 18, 24), dtype=np.uint8)
        cv2.circle(canvas, (tx_px, ty_px), 24, (45, 52, 68), 2, cv2.LINE_AA)
        if face is None:
            dot_color = (60, 80, 240)
        elif not ready:
            dot_color = (40, 180, 255)
            s_prog = min(max(settle_frac, 0.0), 1.0)
            cv2.ellipse(canvas, (tx_px, ty_px), (24, 24), -90, 0, int(360 * s_prog), (40, 180, 255), 3, cv2.LINE_AA)
        else:
            dot_color = (80, 245, 160)
        if rec_frac > 0.0:
            r_prog = min(max(rec_frac, 0.0), 1.0)
            cv2.ellipse(canvas, (tx_px, ty_px), (24, 24), -90, 0, int(360 * r_prog), (80, 245, 160), 4, cv2.LINE_AA)
        cv2.circle(canvas, (tx_px, ty_px), 8, dot_color, -1, cv2.LINE_AA)
        cv2.circle(canvas, (tx_px, ty_px), 3, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.putText(canvas, footer, (40, h - 42), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (200, 210, 225), 2, cv2.LINE_AA)
        return canvas

    existing_count = len(target_list)
    total_sessions = max(0, int(sessions))
    if total_sessions == 0 and not head_sweep:
        total_sessions = 1
    completed_sessions = 0
    aborted = False

    blank = np.full((h, w, 3), (16, 18, 24), dtype=np.uint8)
    _fullscreen_window(win_name, blank, backend=backend)

    try:
        for s_idx in range(total_sessions):
            cur_session_id = base_session_id + s_idx
            posture_hint = POSTURE_PROMPTS[cur_session_id % len(POSTURE_PROMPTS)]

            if not _run_prep_card(
                win_name, cap, config, w, h, f"ROUND {s_idx + 1}/{total_sessions}", posture_hint
            ):
                aborted = True
                break

            # Stage 1: 24 snake-ordered 6x4 centers
            round_aborted = False
            for idx, (tx, ty) in enumerate(grid):
                collected = 0
                point_start = time.monotonic()
                while collected < samples_per_dot:
                    ok, frame = cap.read()
                    if not ok:
                        continue
                    if config.mirror_camera:
                        frame = cv2.flip(frame, 1)
                    now = time.monotonic()
                    face, _ = tracker.process(frame, now)
                    elapsed_pt = now - point_start
                    ready = elapsed_pt >= settle_seconds

                    if ready and face is not None and not face.is_blinking:
                        _record_sample(face, tx, ty, stage_id=0, sess_id=cur_session_id)
                        collected += 1

                    canvas = _draw_dot_canvas(
                        tx,
                        ty,
                        face,
                        ready,
                        elapsed_pt / max(settle_seconds, 1e-3),
                        collected / float(samples_per_dot),
                        f"Round {s_idx + 1}/{total_sessions} ({posture_hint}) | Zone {idx + 1}/{len(grid)} | Total: {len(target_list)}",
                    )
                    cv2.imshow(win_name, canvas)
                    if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                        round_aborted = True
                        break
                if round_aborted:
                    break

            if round_aborted:
                aborted = True
                break

            # Stage 2: Smooth pursuit orb across full screen
            if pursuit_seconds > 0.0:
                pursuit_start = time.monotonic()
                while True:
                    elapsed = time.monotonic() - pursuit_start
                    if elapsed >= pursuit_seconds:
                        break
                    ok, frame = cap.read()
                    if not ok:
                        continue
                    if config.mirror_camera:
                        frame = cv2.flip(frame, 1)
                    now = time.monotonic()
                    face, _ = tracker.process(frame, now)

                    tx, ty, phase_label = _smooth_pursuit_point(elapsed, pursuit_seconds, w, h)
                    if face is not None and not face.is_blinking:
                        _record_sample(face, tx, ty, stage_id=1, sess_id=cur_session_id)

                    canvas = np.full((h, w, 3), (16, 18, 24), dtype=np.uint8)
                    cv2.circle(canvas, (tx, ty), 22, (45, 72, 92), 2, cv2.LINE_AA)
                    cv2.circle(canvas, (tx, ty), 10, (70, 235, 255) if face else (60, 80, 240), -1, cv2.LINE_AA)
                    cv2.circle(canvas, (tx, ty), 3, (255, 255, 255), -1, cv2.LINE_AA)
                    rem = max(0.0, pursuit_seconds - elapsed)
                    cv2.putText(
                        canvas,
                        f"Round {s_idx + 1}/{total_sessions}: Follow the orb ({phase_label}) | {rem:.0f}s left | Total: {len(target_list)}",
                        (40, h - 42),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.72,
                        (200, 210, 225),
                        2,
                        cv2.LINE_AA,
                    )
                    cv2.imshow(win_name, canvas)
                    if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                        round_aborted = True
                        break
                if round_aborted:
                    aborted = True
                    break

            completed_sessions += 1

        # Stage 3: 9-dot Fixation-under-Head-Motion sweep (stage_id = 2)
        if not aborted and head_sweep:
            sweep_dur = max(1.0, float(head_sweep_seconds))
            sweep_settle = 0.75
            sweep_session_id = base_session_id + total_sessions
            sweep_pts = _build_head_sweep_9_points(w, h)
            sweep_title = f"HEAD-MOTION SWEEP (9 dots x {sweep_dur:.0f}s)"
            sweep_subtitle = (
                "Keep eyes LOCKED on dot while moving head UP/DOWN, CLOSER/BACK, LEFT/RIGHT"
            )
            if not _run_prep_card(win_name, cap, config, w, h, sweep_title, sweep_subtitle):
                aborted = True
            else:
                sweep_aborted = False
                for idx, (tx, ty) in enumerate(sweep_pts):
                    point_start = time.monotonic()
                    while True:
                        ok, frame = cap.read()
                        if not ok:
                            continue
                        if config.mirror_camera:
                            frame = cv2.flip(frame, 1)
                        now = time.monotonic()
                        face, _ = tracker.process(frame, now)
                        elapsed_pt = now - point_start
                        ready = elapsed_pt >= sweep_settle
                        rec_elapsed = max(0.0, elapsed_pt - sweep_settle)
                        if ready and rec_elapsed >= sweep_dur:
                            break

                        if ready and face is not None and not face.is_blinking:
                            _record_sample(face, tx, ty, stage_id=2, sess_id=sweep_session_id)

                        frac = rec_elapsed / sweep_dur
                        if not ready:
                            cue = "Lock eyes on dot..."
                        elif frac < 1.0 / 3.0:
                            cue = "Eyes LOCKED on dot -> Move head UP & DOWN slowly"
                        elif frac < 2.0 / 3.0:
                            cue = "Eyes LOCKED on dot -> Lean CLOSER & BACK slowly"
                        else:
                            cue = "Eyes LOCKED on dot -> Shift LEFT & RIGHT + slight tilt"

                        canvas = _draw_dot_canvas(
                            tx,
                            ty,
                            face,
                            ready,
                            elapsed_pt / sweep_settle,
                            frac if ready else 0.0,
                            f"Head-Sweep Dot {idx + 1}/{len(sweep_pts)} | {cue} | Total: {len(target_list)}",
                        )
                        cv2.imshow(win_name, canvas)
                        if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                            sweep_aborted = True
                            break
                    if sweep_aborted:
                        aborted = True
                        break
                if not sweep_aborted:
                    completed_sessions += 1
    finally:
        cv2.destroyWindow(win_name)

    new_samples = len(target_list) - existing_count
    if aborted and completed_sessions == 0 and new_samples < 20:
        return None
    if not target_list:
        return None

    target_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "eye_a": np.asarray(eye_a_list, dtype=np.uint8),
        "eye_b": np.asarray(eye_b_list, dtype=np.uint8),
        "face": np.asarray(face_list, dtype=np.uint8),
        "meta": np.asarray(meta_list, dtype=np.float32),
        "target_xy": np.asarray(target_list, dtype=np.float32),
        "stage_ids": np.asarray(stage_list, dtype=np.int32),
        "session_ids": np.asarray(session_list, dtype=np.int32),
        "screen_size": np.array([w, h], dtype=np.int32),
        "schema_version": np.int32(2),
    }
    if extra_fields:
        for k, v in extra_fields.items():
            if k not in payload:
                payload[k] = v
    np.savez_compressed(target_path, **payload)
    return target_path


def collect_personal_gestures_dataset(
    cap: cv2.VideoCapture,
    tracker: MediaPipeTracker,
    config: VisionConfig,
    out_path: Path | None = None,
    extra_fields: dict[str, Any] | None = None,
) -> Path | None:
    """Collect ~55s personal hand gesture dataset (78-d features x 5 classes) into .npz."""
    prompts = [
        ("idle_relaxed", 15.0, "Relax hand on desk / hover / move casually (NO gestures!)"),
        ("pinch", 10.0, "Pinch thumb + index deliberately (try varied angles/distances)"),
        ("fist_close", 10.0, "Make a TIGHT clenched fist with thumb tucked in"),
        ("open_palm", 10.0, "Hold open palm with all fingers clearly spread"),
        ("peace", 10.0, "Show clear V / peace sign (2 fingers up, rest curled)"),
    ]
    label_to_id = {name: i for i, name in enumerate(GESTURE_CLASSES)}

    win_name = "Vision Gesture Collector (ESC to cancel)"
    features_list: list[np.ndarray] = []
    labels_list: list[int] = []

    try:
        for class_name, duration_s, hint in prompts:
            class_id = label_to_id[class_name]

            # 3-second prep countdown
            prep_start = time.monotonic()
            while True:
                elapsed = time.monotonic() - prep_start
                if elapsed >= 3.0:
                    break
                ok, frame = cap.read()
                if not ok:
                    continue
                if config.mirror_camera:
                    frame = cv2.flip(frame, 1)
                view = cv2.resize(frame, (800, 520))
                rem = 3.0 - elapsed
                cv2.rectangle(view, (0, 0), (800, 96), (20, 24, 34), -1)
                cv2.putText(
                    view,
                    f"NEXT: {class_name.upper()} in {rem:.1f}s",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (90, 230, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(view, hint, (20, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (220, 225, 235), 1, cv2.LINE_AA)
                cv2.imshow(win_name, view)
                if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                    return None

            # Record frames for class
            rec_start = time.monotonic()
            class_count = 0
            while True:
                elapsed = time.monotonic() - rec_start
                if elapsed >= duration_s:
                    break
                ok, frame = cap.read()
                if not ok:
                    continue
                if config.mirror_camera:
                    frame = cv2.flip(frame, 1)
                now = time.monotonic()
                _, hand = tracker.process(frame, now)

                if hand is not None:
                    features_list.append(extract_hand_feature_vector(hand))
                    labels_list.append(class_id)
                    class_count += 1

                view = cv2.resize(frame, (800, 520))
                if hand is not None:
                    for i in range(21):
                        px = int(hand.landmarks[i, 0] * 800)
                        py = int(hand.landmarks[i, 1] * 520)
                        cv2.circle(view, (px, py), 4, (80, 255, 160), -1, cv2.LINE_AA)

                rem = max(0.0, duration_s - elapsed)
                cv2.rectangle(view, (0, 0), (800, 96), (22, 32, 26) if hand else (42, 20, 20), -1)
                cv2.putText(
                    view,
                    f"RECORDING [{class_name}] {rem:.1f}s | Samples: {class_count}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.85,
                    (100, 250, 160) if hand else (100, 120, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(view, hint, (20, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (225, 230, 240), 1, cv2.LINE_AA)
                cv2.imshow(win_name, view)
                if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                    return None
    finally:
        cv2.destroyWindow(win_name)

    target_path = out_path if out_path is not None else config.personal_gestures_data_path
    target_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "features": np.asarray(features_list, dtype=np.float32),
        "labels": np.asarray(labels_list, dtype=np.int64),
        "class_names": np.asarray(GESTURE_CLASSES),
    }
    if extra_fields:
        for k, v in extra_fields.items():
            if k not in payload:
                payload[k] = v
    np.savez_compressed(target_path, **payload)
    return target_path
