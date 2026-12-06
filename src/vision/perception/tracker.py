"""MediaPipe FaceLandmarker + HandLandmarker wrapper with MPIIGaze-compatible 36x60 eye cropping."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import cv2
import numpy as np


# MediaPipe 478-landmark indices (subject's right = image-left on unmirrored frame)
EYE_A_OUTER = 33
EYE_A_INNER = 133
EYE_A_TOP = 159
EYE_A_BOTTOM = 145
EYE_A_IRIS = 468

EYE_B_INNER = 362
EYE_B_OUTER = 263
EYE_B_TOP = 386
EYE_B_BOTTOM = 374
EYE_B_IRIS = 473

EYE_PATCH_H = 36
EYE_PATCH_W = 60
FACE_PATCH_SIZE = 96


@dataclass
class FaceObservation:
    """Extracted facial/eye signals from a single webcam frame."""

    eye_a_patch: np.ndarray  # (36, 60) uint8 grayscale CLAHE (canonical orientation)
    eye_b_patch: np.ndarray  # (36, 60) uint8 grayscale CLAHE (horizontally flipped for GazeNet)
    head_pitch: float  # radians
    head_yaw: float  # radians
    head_roll: float  # radians
    iris_a_rx: float  # normalized iris x inside eye A [0..1]
    iris_a_ry: float  # normalized iris y inside eye A [0..1]
    iris_b_rx: float  # normalized iris x inside eye B [0..1]
    iris_b_ry: float  # normalized iris y inside eye B [0..1]
    face_cx: float  # normalized face center x [0..1]
    face_cy: float  # normalized face center y [0..1]
    face_scale: float  # normalized inter-ocular distance
    blink_a: float  # blendshape [0..1]
    blink_b: float  # blendshape [0..1]
    blend_gaze_x: float = 0.0  # ARKit eyeLookOut/In horizontal signal
    blend_gaze_y: float = 0.0  # ARKit eyeLookDown/Up vertical signal
    face_patch: np.ndarray | None = None  # (96, 96) uint8 grayscale CLAHE face crop

    @property
    def is_blinking(self) -> bool:
        return self.blink_a > 0.55 or self.blink_b > 0.55


@dataclass
class HandObservation:
    """Extracted hand skeleton & normalized micro-gesture primitives."""

    landmarks: np.ndarray  # (21, 3) float32 normalized coordinates
    handedness: str
    palm_size: float
    pinch_ratio: float
    pinch_midpoint: tuple[float, float]
    wrist_xy: tuple[float, float]
    palm_center_xy: tuple[float, float]
    fingers_extended: tuple[bool, bool, bool, bool]  # index, middle, ring, pinky
    is_tight_fist: bool = False
    world_landmarks: np.ndarray | None = None  # (21, 3) float32 metric 3D meters
    thumb_index_gap_cm: float | None = None
    finger_straightness: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    palm_front_facing: float = 1.0


def compute_corner_iris_offset(
    corner_left: tuple[float, float],
    corner_right: tuple[float, float],
    iris: tuple[float, float],
) -> tuple[float, float]:
    """Compute rigid corner-anchored, roll-compensated iris offset (dx, dy).

    Anchoring to the outer/inner eye corners avoids eyelid droop corruption on
    downward gaze, unlike eyelid top/bottom normalization.
    """
    lx, ly = corner_left
    rx, ry = corner_right
    if lx > rx:
        lx, ly, rx, ry = rx, ry, lx, ly

    dx = rx - lx
    dy = ry - ly
    eye_width = max(8.0, math.hypot(dx, dy))
    ux = dx / eye_width
    uy = dy / eye_width
    vx = -uy
    vy = ux

    mx = (lx + rx) * 0.5
    my = (ly + ry) * 0.5
    ix, iy = iris
    ox = ix - mx
    oy = iy - my

    iris_dx = (ox * ux + oy * uy) / eye_width
    iris_dy = (ox * vx + oy * vy) / eye_width
    return float(np.clip(iris_dx, -0.6, 0.6)), float(np.clip(iris_dy, -0.6, 0.6))


def rotation_matrix_to_euler_xyz(rot: np.ndarray) -> tuple[float, float, float]:
    """Convert 3x3 rotation matrix into (pitch, yaw, roll) in radians."""
    sy = math.hypot(float(rot[0, 0]), float(rot[1, 0]))
    singular = sy < 1e-6
    if not singular:
        pitch = math.atan2(float(rot[2, 1]), float(rot[2, 2]))
        yaw = math.atan2(float(-rot[2, 0]), sy)
        roll = math.atan2(float(rot[1, 0]), float(rot[0, 0]))
    else:
        pitch = math.atan2(float(-rot[1, 2]), float(rot[1, 1]))
        yaw = math.atan2(float(-rot[2, 0]), sy)
        roll = 0.0
    return pitch, yaw, roll


def crop_normalized_eye_patch(
    gray_frame: np.ndarray,
    corner_left: tuple[float, float],
    corner_right: tuple[float, float],
    flip_horizontal: bool = False,
    clahe: cv2.CLAHE | None = None,
) -> np.ndarray:
    """Extract roll-aligned 36x60 grayscale eye patch matching MPIIGaze conventions."""
    lx, ly = corner_left
    rx, ry = corner_right
    # Ensure left corner has smaller x so patch is upright
    if lx > rx:
        lx, ly, rx, ry = rx, ry, lx, ly

    dx = rx - lx
    dy = ry - ly
    eye_width = max(8.0, math.hypot(dx, dy))
    angle_deg = math.degrees(math.atan2(dy, dx))
    cx = (lx + rx) * 0.5
    cy = (ly + ry) * 0.5

    # MPIIGaze eye patch spans ~1.65x inter-corner distance horizontally, aspect 60:36
    crop_w = eye_width * 1.65
    crop_h = crop_w * (EYE_PATCH_H / EYE_PATCH_W)

    rot_mat = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    # Shift center to output patch center and scale directly to 60x36
    scale = EYE_PATCH_W / max(crop_w, 1.0)
    rot_mat[0, 0] *= scale
    rot_mat[0, 1] *= scale
    rot_mat[1, 0] *= scale
    rot_mat[1, 1] *= scale
    rot_mat[0, 2] = (EYE_PATCH_W * 0.5) - (rot_mat[0, 0] * cx + rot_mat[0, 1] * cy)
    rot_mat[1, 2] = (EYE_PATCH_H * 0.5) - (rot_mat[1, 0] * cx + rot_mat[1, 1] * cy)

    patch = cv2.warpAffine(
        gray_frame,
        rot_mat,
        (EYE_PATCH_W, EYE_PATCH_H),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    if clahe is not None:
        patch = clahe.apply(patch)
    else:
        patch = cv2.equalizeHist(patch)

    if flip_horizontal:
        patch = cv2.flip(patch, 1)

    return patch.astype(np.uint8)


def crop_face_patch(
    gray_frame: np.ndarray,
    eye_a_mid: tuple[float, float],
    eye_b_mid: tuple[float, float],
    clahe: cv2.CLAHE | None = None,
) -> np.ndarray:
    """Extract axis-aligned 96x96 face crop anchored to eye midpoint for posture/parallax context."""
    iod = max(16.0, math.hypot(eye_b_mid[0] - eye_a_mid[0], eye_b_mid[1] - eye_a_mid[1]))
    cx = 0.5 * (eye_a_mid[0] + eye_b_mid[0])
    cy = 0.5 * (eye_a_mid[1] + eye_b_mid[1]) + 0.30 * iod
    side = iod * 3.1
    scale = FACE_PATCH_SIZE / max(side, 1.0)
    rot_mat = np.array(
        [
            [scale, 0.0, FACE_PATCH_SIZE * 0.5 - scale * cx],
            [0.0, scale, FACE_PATCH_SIZE * 0.5 - scale * cy],
        ],
        dtype=np.float32,
    )
    patch = cv2.warpAffine(
        gray_frame,
        rot_mat,
        (FACE_PATCH_SIZE, FACE_PATCH_SIZE),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    if clahe is not None:
        patch = clahe.apply(patch)
    return patch.astype(np.uint8)


def extract_hand_observation(
    landmarks_xyz: np.ndarray,
    handedness: str = "Right",
    world_landmarks: np.ndarray | None = None,
) -> HandObservation:
    """Compute angle-invariant 3D + scale-invariant geometric primitives from 21 hand landmarks."""
    lm = np.asarray(landmarks_xyz, dtype=np.float32)
    wrist_2d = lm[0, :2]
    middle_mcp_2d = lm[9, :2]
    palm_size = max(1e-4, float(np.linalg.norm(middle_mcp_2d - wrist_2d)))

    has_world = world_landmarks is not None
    pts3d = np.asarray(world_landmarks, dtype=np.float32) if has_world else lm[:, :3]
    wrist3 = pts3d[0]
    v_len = pts3d[9] - wrist3
    v_wid = pts3d[5] - pts3d[17]
    palm_len = float(np.linalg.norm(v_len))
    palm_wid = float(np.linalg.norm(v_wid))
    palm_size_3d = max(1e-4, palm_len, palm_wid)

    n_vec = np.cross(v_wid, v_len)
    n_norm = float(np.linalg.norm(n_vec))
    palm_front_facing = abs(float(n_vec[2]) / n_norm) if n_norm > 1e-6 else 1.0
    z_weight = 0.42 + 0.58 * palm_front_facing

    thumb_tip_2d = lm[4, :2]
    index_tip_2d = lm[8, :2]
    diff_3d = pts3d[4] - pts3d[8]
    pinch_dist_3d = float(
        math.sqrt(
            float(diff_3d[0]) ** 2
            + float(diff_3d[1]) ** 2
            + (float(diff_3d[2]) * z_weight) ** 2
        )
    )
    pinch_ratio = pinch_dist_3d / palm_size_3d
    thumb_index_gap_cm = (pinch_dist_3d * 100.0) if has_world else None
    pinch_mid = (
        float((thumb_tip_2d[0] + index_tip_2d[0]) * 0.5),
        float((thumb_tip_2d[1] + index_tip_2d[1]) * 0.5),
    )

    palm_center = np.mean(lm[[0, 5, 9, 13, 17], :2], axis=0)

    def _pip_cos(mcp_idx: int, pip_idx: int, tip_idx: int) -> float:
        v1 = pts3d[pip_idx] - pts3d[mcp_idx]
        v2 = pts3d[tip_idx] - pts3d[pip_idx]
        denom = max(float(np.linalg.norm(v1) * np.linalg.norm(v2)), 1e-6)
        return float(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0))

    cos_vals = (
        _pip_cos(5, 6, 8),
        _pip_cos(9, 10, 12),
        _pip_cos(13, 14, 16),
        _pip_cos(17, 18, 20),
    )
    straightness = (
        float(np.clip((cos_vals[0] + 1.0) * 0.5, 0.0, 1.0)),
        float(np.clip((cos_vals[1] + 1.0) * 0.5, 0.0, 1.0)),
        float(np.clip((cos_vals[2] + 1.0) * 0.5, 0.0, 1.0)),
        float(np.clip((cos_vals[3] + 1.0) * 0.5, 0.0, 1.0)),
    )

    def _is_extended(tip_idx: int, pip_idx: int, cos_pip: float) -> bool:
        d_tip = float(np.linalg.norm(pts3d[tip_idx] - wrist3))
        d_pip = float(np.linalg.norm(pts3d[pip_idx] - wrist3))
        if has_world:
            return (cos_pip >= 0.58) and (d_tip > d_pip * 1.08)
        return (d_tip > d_pip * 1.15) and (cos_pip >= 0.40)

    fingers = (
        _is_extended(8, 6, cos_vals[0]),    # index
        _is_extended(12, 10, cos_vals[1]),  # middle
        _is_extended(16, 14, cos_vals[2]),  # ring
        _is_extended(20, 18, cos_vals[3]),  # pinky
    )

    # 3D angle-invariant clenched-fist check so a relaxed resting hand is never mistaken for a fist
    def _is_tightly_curled(tip_idx: int, pip_idx: int, mcp_idx: int, cos_pip: float) -> bool:
        d_tip_wrist = float(np.linalg.norm(pts3d[tip_idx] - wrist3))
        d_pip_wrist = float(np.linalg.norm(pts3d[pip_idx] - wrist3))
        d_tip_mcp = float(np.linalg.norm(pts3d[tip_idx] - pts3d[mcp_idx]))
        bent = (d_tip_wrist <= d_pip_wrist * 1.02) and (
            (cos_pip <= 0.15) or (d_tip_wrist < d_pip_wrist * 0.92)
        )
        return bent and (d_tip_mcp < palm_size_3d * 0.65)

    curled_all = (
        (not any(fingers))
        and _is_tightly_curled(8, 6, 5, cos_vals[0])
        and _is_tightly_curled(12, 10, 9, cos_vals[1])
        and _is_tightly_curled(16, 14, 13, cos_vals[2])
        and _is_tightly_curled(20, 18, 17, cos_vals[3])
    )
    thumb_tuck_dist = min(
        float(np.linalg.norm(pts3d[4] - pts3d[6])),
        float(np.linalg.norm(pts3d[4] - pts3d[10])),
        float(np.linalg.norm(pts3d[4] - pts3d[5])),
    )
    is_tight_fist = bool(curled_all and (thumb_tuck_dist < palm_size_3d * 0.78))

    return HandObservation(
        landmarks=lm,
        handedness=handedness,
        palm_size=palm_size,
        pinch_ratio=pinch_ratio,
        pinch_midpoint=pinch_mid,
        wrist_xy=(float(wrist_2d[0]), float(wrist_2d[1])),
        palm_center_xy=(float(palm_center[0]), float(palm_center[1])),
        fingers_extended=fingers,
        is_tight_fist=is_tight_fist,
        world_landmarks=np.asarray(world_landmarks, dtype=np.float32) if has_world else None,
        thumb_index_gap_cm=thumb_index_gap_cm,
        finger_straightness=straightness,
        palm_front_facing=palm_front_facing,
    )


def extract_canonical_hand_features_v2(hand: HandObservation) -> np.ndarray:
    """Build 78-d 3D rotation-, scale-, translation-, and handedness-invariant hand features."""
    pts = np.asarray(
        hand.world_landmarks if hand.world_landmarks is not None else hand.landmarks,
        dtype=np.float32,
    )
    wrist = pts[0]
    palm_len_v = pts[9] - wrist
    palm_len = float(np.linalg.norm(palm_len_v))
    palm_wid_v = pts[5] - pts[17]
    palm_wid = float(np.linalg.norm(palm_wid_v))
    scale = max(1e-4, 0.5 * (palm_len + palm_wid)) if palm_wid > 1e-4 else max(1e-4, palm_len)

    e_y = palm_len_v / max(palm_len, 1e-6)
    x_raw = -palm_wid_v if hand.handedness.lower().startswith("left") else palm_wid_v
    x_ortho = x_raw - float(np.dot(x_raw, e_y)) * e_y
    x_norm = float(np.linalg.norm(x_ortho))
    if x_norm < 1e-5:
        fallback = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        if abs(float(np.dot(fallback, e_y))) > 0.9:
            fallback = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        x_ortho = fallback - float(np.dot(fallback, e_y)) * e_y
        x_norm = max(1e-6, float(np.linalg.norm(x_ortho)))
    e_x = x_ortho / x_norm
    e_z = np.cross(e_x, e_y)
    basis = np.stack([e_x, e_y, e_z], axis=1)  # (3, 3)

    rel_canon = ((pts - wrist[None, :]) / scale) @ basis  # (21, 3) -> 63 floats

    tips = (8, 12, 16, 20)
    mcps = (5, 9, 13, 17)
    tip_wrist = [float(np.linalg.norm(pts[t] - wrist)) / scale for t in tips]
    tip_mcp = [float(np.linalg.norm(pts[t] - pts[m])) / scale for t, m in zip(tips, mcps)]
    thumb_feats = [
        float(np.linalg.norm(pts[4] - pts[8])) / scale,
        float(np.linalg.norm(pts[4] - pts[6])) / scale,
        float(np.linalg.norm(pts[4] - pts[10])) / scale,
    ]
    geom = np.array(
        [*hand.finger_straightness, *tip_wrist, *tip_mcp, *thumb_feats],
        dtype=np.float32,
    )
    return np.concatenate([rel_canon.reshape(-1), geom]).astype(np.float32)


def extract_hand_feature_vector(hand: HandObservation) -> np.ndarray:
    """Build 78-d translation- & scale-invariant feature vector for GestureNet."""
    lm = np.asarray(hand.landmarks, dtype=np.float32)
    scale = max(float(hand.palm_size), 1e-4)
    rel = (lm - lm[0:1, :]) / scale  # (21, 3) -> 63 floats

    wrist = lm[0, :2]
    tips = (8, 12, 16, 20)
    pips = (6, 10, 14, 18)
    mcps = (5, 9, 13, 17)

    tip_wrist = [float(np.linalg.norm(lm[t, :2] - wrist)) / scale for t in tips]
    tip_pip_ratio = [
        float(np.linalg.norm(lm[t, :2] - wrist))
        / max(float(np.linalg.norm(lm[p, :2] - wrist)), 1e-4)
        for t, p in zip(tips, pips)
    ]
    tip_mcp = [float(np.linalg.norm(lm[t, :2] - lm[m, :2])) / scale for t, m in zip(tips, mcps)]

    thumb_tip = lm[4, :2]
    thumb_feats = [
        float(np.linalg.norm(thumb_tip - lm[8, :2])) / scale,
        float(np.linalg.norm(thumb_tip - lm[6, :2])) / scale,
        float(np.linalg.norm(thumb_tip - lm[10, :2])) / scale,
    ]

    geom = np.array([*tip_wrist, *tip_pip_ratio, *tip_mcp, *thumb_feats], dtype=np.float32)
    return np.concatenate([rel.reshape(-1), geom]).astype(np.float32)


class MediaPipeTracker:
    """Real-time Face + Iris + Hand tracker built on MediaPipe Tasks API."""

    def __init__(
        self,
        face_model_path: Path,
        hand_model_path: Path,
        min_detection_confidence: float = 0.5,
    ) -> None:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        self._mp = mp
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        self._last_ts_ms = 0

        face_opts = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(face_model_path)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=min_detection_confidence,
            min_face_presence_confidence=min_detection_confidence,
            min_tracking_confidence=min_detection_confidence,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        hand_opts = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(hand_model_path)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=min(0.45, min_detection_confidence),
            min_hand_presence_confidence=min(0.35, min_detection_confidence),
            min_tracking_confidence=min(0.35, min_detection_confidence),
        )

        self._face_landmarker = mp_vision.FaceLandmarker.create_from_options(face_opts)
        self._hand_landmarker = mp_vision.HandLandmarker.create_from_options(hand_opts)

    def close(self) -> None:
        self._face_landmarker.close()
        self._hand_landmarker.close()

    def process(
        self,
        bgr_frame: np.ndarray,
        timestamp_s: float,
    ) -> tuple[FaceObservation | None, HandObservation | None]:
        h, w = bgr_frame.shape[:2]
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)

        ts_ms = max(self._last_ts_ms + 1, int(timestamp_s * 1000.0))
        self._last_ts_ms = ts_ms
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)

        face_obs = self._extract_face(mp_image, gray, w, h, ts_ms)
        hand_obs = self._extract_hand(mp_image, ts_ms)
        return face_obs, hand_obs

    def _extract_face(
        self,
        mp_image,
        gray: np.ndarray,
        w: int,
        h: int,
        ts_ms: int,
    ) -> FaceObservation | None:
        result = self._face_landmarker.detect_for_video(mp_image, ts_ms)
        if not result.face_landmarks:
            return None

        lms = result.face_landmarks[0]
        if len(lms) < 474:
            return None

        def pt(idx: int) -> tuple[float, float]:
            return (lms[idx].x * w, lms[idx].y * h)

        a_outer, a_inner = pt(EYE_A_OUTER), pt(EYE_A_INNER)
        a_iris = pt(EYE_A_IRIS)
        b_inner, b_outer = pt(EYE_B_INNER), pt(EYE_B_OUTER)
        b_iris = pt(EYE_B_IRIS)

        eye_a_patch = crop_normalized_eye_patch(
            gray, a_outer, a_inner, flip_horizontal=False, clahe=self._clahe
        )
        eye_b_patch = crop_normalized_eye_patch(
            gray, b_inner, b_outer, flip_horizontal=False, clahe=self._clahe
        )

        iris_a_rx, iris_a_ry = compute_corner_iris_offset(a_outer, a_inner, a_iris)
        iris_b_rx, iris_b_ry = compute_corner_iris_offset(b_inner, b_outer, b_iris)

        head_pitch, head_yaw, head_roll = 0.0, 0.0, 0.0
        if result.facial_transformation_matrixes:
            mat = np.asarray(result.facial_transformation_matrixes[0], dtype=np.float32)
            rot = mat[:3, :3]
            zv = rot[:, 2]
            head_pitch = math.asin(float(np.clip(zv[1], -1.0, 1.0)))
            head_yaw = math.atan2(float(zv[0]), float(zv[2]))
            head_roll = math.atan2(float(rot[1, 0]), float(rot[0, 0]))

        blink_a, blink_b = 0.0, 0.0
        blend_gaze_x, blend_gaze_y = 0.0, 0.0
        if result.face_blendshapes:
            scores = {b.category_name: b.score for b in result.face_blendshapes[0]}
            blink_a = float(scores.get("eyeBlinkRight", 0.0))
            blink_b = float(scores.get("eyeBlinkLeft", 0.0))
            blend_gaze_x = 0.5 * (
                (float(scores.get("eyeLookOutRight", 0.0)) - float(scores.get("eyeLookInRight", 0.0)))
                + (float(scores.get("eyeLookInLeft", 0.0)) - float(scores.get("eyeLookOutLeft", 0.0)))
            )
            blend_gaze_y = 0.5 * (
                (float(scores.get("eyeLookDownLeft", 0.0)) - float(scores.get("eyeLookUpLeft", 0.0)))
                + (float(scores.get("eyeLookDownRight", 0.0)) - float(scores.get("eyeLookUpRight", 0.0)))
            )

        eye_a_mid = ((a_outer[0] + a_inner[0]) * 0.5, (a_outer[1] + a_inner[1]) * 0.5)
        eye_b_mid = ((b_inner[0] + b_outer[0]) * 0.5, (b_inner[1] + b_outer[1]) * 0.5)
        face_patch = crop_face_patch(gray, eye_a_mid, eye_b_mid, clahe=self._clahe)
        face_cx = ((eye_a_mid[0] + eye_b_mid[0]) * 0.5) / max(w, 1)
        face_cy = ((eye_a_mid[1] + eye_b_mid[1]) * 0.5) / max(h, 1)
        face_scale = math.hypot(eye_b_mid[0] - eye_a_mid[0], eye_b_mid[1] - eye_a_mid[1]) / max(w, 1)

        return FaceObservation(
            eye_a_patch=eye_a_patch,
            eye_b_patch=eye_b_patch,
            head_pitch=head_pitch,
            head_yaw=head_yaw,
            head_roll=head_roll,
            iris_a_rx=iris_a_rx,
            iris_a_ry=iris_a_ry,
            iris_b_rx=iris_b_rx,
            iris_b_ry=iris_b_ry,
            face_cx=face_cx,
            face_cy=face_cy,
            face_scale=face_scale,
            blink_a=blink_a,
            blink_b=blink_b,
            blend_gaze_x=blend_gaze_x,
            blend_gaze_y=blend_gaze_y,
            face_patch=face_patch,
        )

    def _extract_hand(self, mp_image, ts_ms: int) -> HandObservation | None:
        result = self._hand_landmarker.detect_for_video(mp_image, ts_ms)
        if not result.hand_landmarks:
            return None
        lms = result.hand_landmarks[0]
        arr = np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32)
        world_arr: np.ndarray | None = None
        if getattr(result, "hand_world_landmarks", None):
            w_lms = result.hand_world_landmarks[0]
            if len(w_lms) == 21:
                world_arr = np.array([[p.x, p.y, p.z] for p in w_lms], dtype=np.float32)
        handed = "Right"
        if result.handedness and result.handedness[0]:
            handed = str(result.handedness[0][0].category_name)
        return extract_hand_observation(arr, handedness=handed, world_landmarks=world_arr)
