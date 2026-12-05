"""Download and verify MediaPipe Tasks .task model bundles."""

from __future__ import annotations

from pathlib import Path
import urllib.request

FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)
HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)


def download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)
    return dest


def ensure_mediapipe_models(models_dir: Path, force: bool = False) -> tuple[Path, Path]:
    """Ensure face_landmarker.task and hand_landmarker.task exist in models_dir."""
    models_dir.mkdir(parents=True, exist_ok=True)
    face_path = models_dir / "face_landmarker.task"
    hand_path = models_dir / "hand_landmarker.task"

    if force or not face_path.exists():
        download_file(FACE_LANDMARKER_URL, face_path)
    if force or not hand_path.exists():
        download_file(HAND_LANDMARKER_URL, hand_path)

    return face_path, hand_path
