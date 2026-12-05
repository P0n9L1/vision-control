"""ONNX GazeNet inference wrapper with automatic MediaPipe baseline fallback."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from vision.perception.tracker import FACE_PATCH_SIZE, FaceObservation


@dataclass(frozen=True)
class GazePrediction:
    """Unified output from GazeNet ONNX (or MediaPipe baseline)."""

    pitch: float
    yaw: float
    embedding: np.ndarray | None
    feature_mode: str  # "gazenet_onnx" or "mediapipe_baseline"


def preprocess_eye_patch(patch_uint8: np.ndarray) -> np.ndarray:
    """Normalize a (36, 60) uint8 eye crop into float32 [-1, 1] with shape (1, 36, 60)."""
    arr = np.asarray(patch_uint8, dtype=np.float32)
    arr = (arr / 255.0 - 0.5) / 0.5
    return arr[np.newaxis, :, :]


def preprocess_face_patch(patch_uint8: np.ndarray | None) -> np.ndarray:
    """Normalize a (96, 96) uint8 face crop into float32 [-1, 1] with shape (1, 96, 96)."""
    if patch_uint8 is None:
        return np.zeros((1, FACE_PATCH_SIZE, FACE_PATCH_SIZE), dtype=np.float32)
    return preprocess_eye_patch(patch_uint8)


class GazeEstimator:
    """Loads models/gazenet.onnx when present; falls back cleanly to MediaPipe iris+head features."""

    def __init__(self, onnx_path: Path | None = None) -> None:
        self.onnx_path = onnx_path
        self._session = None
        self.provider_name = "none"

        if onnx_path is not None and onnx_path.exists():
            import onnxruntime as ort

            available = ort.get_available_providers()
            preferred = [
                p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available
            ] or available
            self._session = ort.InferenceSession(str(onnx_path), providers=preferred)
            self.provider_name = self._session.get_providers()[0]

    @property
    def has_neural_model(self) -> bool:
        return self._session is not None

    @property
    def feature_mode(self) -> str:
        return "gazenet_onnx" if self._session is not None else "mediapipe_baseline"

    def predict(self, face: FaceObservation) -> GazePrediction:
        if self._session is None:
            # Clean baseline using rigid corner-anchored iris offset + head pose
            avg_rx = 0.5 * (face.iris_a_rx + face.iris_b_rx)
            avg_ry = 0.5 * (face.iris_a_ry + face.iris_b_ry)
            return GazePrediction(
                pitch=face.head_pitch + avg_ry * 1.6,
                yaw=face.head_yaw + avg_rx * 1.6,
                embedding=None,
                feature_mode="mediapipe_baseline",
            )

        eye_a = preprocess_eye_patch(face.eye_a_patch)
        eye_b = preprocess_eye_patch(face.eye_b_patch)
        batch_eyes = np.stack([eye_a, eye_b], axis=0).astype(np.float32)  # (2, 1, 36, 60)

        # Both eyes share the same unflipped horizontal orientation & head pose
        batch_pose = np.array(
            [
                [face.head_pitch, face.head_yaw],
                [face.head_pitch, face.head_yaw],
            ],
            dtype=np.float32,
        )

        outputs = self._session.run(
            None,
            {"eye_image": batch_eyes, "head_pose": batch_pose},
        )
        gaze_out = np.asarray(outputs[0], dtype=np.float32)  # (2, 2): [pitch, yaw]
        emb_out = np.asarray(outputs[1], dtype=np.float32) if len(outputs) > 1 else None

        avg_pitch = float(np.mean(gaze_out[:, 0]))
        avg_yaw = float(np.mean(gaze_out[:, 1]))
        avg_emb = np.mean(emb_out, axis=0) if emb_out is not None else None

        return GazePrediction(
            pitch=avg_pitch,
            yaw=avg_yaw,
            embedding=avg_emb,
            feature_mode="gazenet_onnx",
        )


AXIS_X_INDICES = (0, 1, 2, 3, 4)
AXIS_Y_INDICES = (5, 6, 7, 8, 9)
HEAD_ONLY_X_INDICES = (1,)
HEAD_ONLY_Y_INDICES = (6,)


def build_calibration_features(
    face: FaceObservation,
    pred: GazePrediction,
    include_embedding: bool = False,
) -> np.ndarray:
    """Build axis-decoupled 10-d feature vector (0..4 horizontal, 5..9 vertical)."""
    core = np.array(
        [
            pred.yaw,
            face.head_yaw,
            face.iris_a_rx,
            face.iris_b_rx,
            face.blend_gaze_x,
            pred.pitch,
            face.head_pitch,
            face.iris_a_ry,
            face.iris_b_ry,
            face.blend_gaze_y,
        ],
        dtype=np.float64,
    )
    if include_embedding and pred.embedding is not None:
        emb = np.asarray(pred.embedding, dtype=np.float64).ravel()
        return np.concatenate([core, emb])
    return core


def build_personal_meta_v2(
    face: FaceObservation,
    pred: GazePrediction,
) -> np.ndarray:
    """Build 14-d posture-aware feature vector: 10 core features + (face_cx, face_cy, face_scale, head_roll)."""
    core10 = build_calibration_features(face, pred).astype(np.float32)
    posture = np.array(
        [face.face_cx, face.face_cy, face.face_scale, face.head_roll],
        dtype=np.float32,
    )
    return np.concatenate([core10, posture]).astype(np.float32)


class PersonalGazeEstimator:
    """Direct screen-coordinate predictor trained on the user's own camera geometry.

    Auto-detects v1 (eye_a, eye_b, meta[10]) vs v2 (eye_a, eye_b, [face], meta[14], [zone_logits])
    ONNX signatures cleanly.
    """

    def __init__(self, onnx_path: Path) -> None:
        import onnxruntime as ort

        self.onnx_path = onnx_path
        available = ort.get_available_providers()
        preferred = [
            p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available
        ] or available
        self._session = ort.InferenceSession(str(onnx_path), providers=preferred)
        self.provider_name = self._session.get_providers()[0]

        input_map = {inp.name: inp for inp in self._session.get_inputs()}
        self._expects_face = "face" in input_map
        meta_inp = input_map.get("meta")
        meta_shape = meta_inp.shape if meta_inp is not None else []
        self._meta_dim = (
            int(meta_shape[1])
            if (len(meta_shape) >= 2 and isinstance(meta_shape[1], int))
            else 10
        )
        self._has_zone_logits = len(self._session.get_outputs()) >= 2

    @property
    def feature_mode(self) -> str:
        if self._expects_face or self._meta_dim >= 14:
            return "personal_gazenet_v2_onnx"
        return "personal_gazenet_onnx"

    def predict_with_zones(
        self,
        face: FaceObservation,
        base_pred: GazePrediction,
        screen_width: int,
        screen_height: int,
    ) -> tuple[float, float, np.ndarray | None]:
        eye_a = preprocess_eye_patch(face.eye_a_patch)[np.newaxis, :, :, :]
        eye_b = preprocess_eye_patch(face.eye_b_patch)[np.newaxis, :, :, :]
        if self._meta_dim >= 14:
            meta = build_personal_meta_v2(face, base_pred)[np.newaxis, :]
        else:
            meta = build_calibration_features(face, base_pred).astype(np.float32)[np.newaxis, :]

        feed: dict[str, np.ndarray] = {"eye_a": eye_a, "eye_b": eye_b, "meta": meta}
        if self._expects_face:
            feed["face"] = preprocess_face_patch(face.face_patch)[np.newaxis, :, :, :]

        outputs = self._session.run(None, feed)
        xy = outputs[0]
        nx = float(np.clip(xy[0, 0], 0.0, 1.0))
        ny = float(np.clip(xy[0, 1], 0.0, 1.0))
        sx = min(max(nx * screen_width, 0.0), float(max(1, screen_width) - 1))
        sy = min(max(ny * screen_height, 0.0), float(max(1, screen_height) - 1))

        zone_probs: np.ndarray | None = None
        if self._has_zone_logits and len(outputs) >= 2:
            logits = np.asarray(outputs[1][0], dtype=np.float64)
            logits -= np.max(logits)
            exps = np.exp(logits)
            zone_probs = exps / np.sum(exps)

        return sx, sy, zone_probs

    def predict_screen_xy(
        self,
        face: FaceObservation,
        base_pred: GazePrediction,
        screen_width: int,
        screen_height: int,
    ) -> tuple[float, float]:
        sx, sy, _ = self.predict_with_zones(face, base_pred, screen_width, screen_height)
        return sx, sy
