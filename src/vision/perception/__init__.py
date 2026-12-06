"""Perception module exports."""

from vision.perception.calibration import CalibrationMetrics, GazeCalibrator, generate_calibration_grid
from vision.perception.camera import list_cameras, list_v4l2_cameras, open_camera, resolve_camera_index
from vision.perception.collector import (
    collect_personal_gaze_dataset,
    collect_personal_gestures_dataset,
)
from vision.perception.gaze_model import (
    GazeEstimator,
    GazePrediction,
    PersonalGazeEstimator,
    build_calibration_features,
    build_personal_meta_v2,
    preprocess_face_patch,
)
from vision.perception.gesture_engine import (
    GESTURE_CLASSES,
    GestureEngine,
    GestureEventType,
    GestureUpdate,
)
from vision.perception.model_assets import ensure_mediapipe_models
from vision.perception.tracker import (
    FACE_PATCH_SIZE,
    FaceObservation,
    HandObservation,
    MediaPipeTracker,
    crop_face_patch,
    extract_canonical_hand_features_v2,
    extract_hand_feature_vector,
)

__all__ = [
    "CalibrationMetrics",
    "FACE_PATCH_SIZE",
    "FaceObservation",
    "GESTURE_CLASSES",
    "GazeCalibrator",
    "GazeEstimator",
    "GazePrediction",
    "GestureEngine",
    "GestureEventType",
    "GestureUpdate",
    "HandObservation",
    "MediaPipeTracker",
    "PersonalGazeEstimator",
    "build_calibration_features",
    "build_personal_meta_v2",
    "collect_personal_gaze_dataset",
    "collect_personal_gestures_dataset",
    "crop_face_patch",
    "ensure_mediapipe_models",
    "extract_canonical_hand_features_v2",
    "extract_hand_feature_vector",
    "generate_calibration_grid",
    "list_cameras",
    "list_v4l2_cameras",
    "open_camera",
    "preprocess_face_patch",
    "resolve_camera_index",
]
