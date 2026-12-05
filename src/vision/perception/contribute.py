"""Opt-in multi-contributor dataset packaging, consent disclosure, and integrity validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import platform
from typing import Any
import uuid
import zipfile

import numpy as np


CONSENT_VERSION = "1.0"
VALID_CAMERA_MOUNTS: tuple[str, ...] = (
    "top_center",
    "top_left",
    "top_right",
    "bottom",
    "side",
    "laptop_builtin",
    "other",
)
VALID_GLASSES: tuple[str, ...] = ("none", "clear", "tinted")
VALID_LIGHTING: tuple[str, ...] = ("daylight", "indoor_bright", "indoor_dim", "mixed")


def generate_subject_id() -> str:
    """Return an anonymous random contributor identifier without personal info."""
    return f"subj_{uuid.uuid4().hex[:12]}"


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class ContributorMetadata:
    """Anonymous setup and consent metadata stored alongside a contributed recording."""

    subject_id: str
    consent_version: str = CONSENT_VERSION
    consent_accepted_utc: str = field(default_factory=utc_now_iso)
    camera_mount: str = "top_center"
    screen_diagonal_inch: float = 24.0
    screen_width: int = 1920
    screen_height: int = 1080
    glasses: str = "none"
    lighting: str = "indoor_bright"
    os_platform: str = field(default_factory=platform.system)

    def validate(self) -> None:
        """Raise ValueError if any consent or hardware setup field is invalid."""
        if not self.subject_id or not self.subject_id.strip():
            raise ValueError("subject_id must be non-empty.")
        if not self.consent_version or not self.consent_version.strip():
            raise ValueError("consent_version must be non-empty.")
        if self.camera_mount not in VALID_CAMERA_MOUNTS:
            raise ValueError(
                f"Invalid camera_mount '{self.camera_mount}'. Valid: {', '.join(VALID_CAMERA_MOUNTS)}"
            )
        if self.glasses not in VALID_GLASSES:
            raise ValueError(
                f"Invalid glasses '{self.glasses}'. Valid: {', '.join(VALID_GLASSES)}"
            )
        if self.lighting not in VALID_LIGHTING:
            raise ValueError(
                f"Invalid lighting '{self.lighting}'. Valid: {', '.join(VALID_LIGHTING)}"
            )
        if self.screen_diagonal_inch <= 0.0:
            raise ValueError("screen_diagonal_inch must be > 0.")
        if self.screen_width <= 0 or self.screen_height <= 0:
            raise ValueError("screen_width and screen_height must be > 0.")

    def to_dict(self) -> dict[str, Any]:
        """Serialize metadata to a JSON-compatible dictionary."""
        self.validate()
        return asdict(self)

    def to_npz_fields(self) -> dict[str, np.ndarray]:
        """Return 0-d numpy arrays safe for np.savez(..., allow_pickle=False)."""
        self.validate()
        return {
            "subject_id": np.asarray(self.subject_id),
            "consent_version": np.asarray(self.consent_version),
            "camera_mount": np.asarray(self.camera_mount),
            "screen_diagonal_inch": np.float32(self.screen_diagonal_inch),
            "glasses": np.asarray(self.glasses),
            "lighting": np.asarray(self.lighting),
            "collected_at_utc": np.asarray(self.consent_accepted_utc),
        }


def build_consent_text(include_gaze: bool, include_gestures: bool) -> str:
    """Build a transparent local-recording consent summary for contributors."""
    lines = [
        f"Vision Opt-In Dataset Contribution (Consent v{CONSENT_VERSION})",
        "",
        "What will be recorded locally:",
    ]
    if include_gaze:
        lines.extend(
            [
                "  [Gaze]    - 60x36 grayscale eye crops (eye_a, eye_b) and 64x64 grayscale face crops (face)",
                "            - 14-d gaze/head-pose vectors, on-screen target coordinates, session/stage IDs",
                "            - Anonymous subject_id + setup metadata (camera mount, screen size, glasses, lighting)",
                "            - Note: Gaze crops contain biometric eye/face appearance; only share with trusted maintainers.",
            ]
        )
    if include_gestures:
        lines.extend(
            [
                "  [Gestures] - ONLY 78-d normalized MediaPipe hand skeleton vectors + class labels (5 classes)",
                "             - ZERO raw webcam photos or video frames are saved for gestures.",
            ]
        )
    lines.extend(
        [
            "",
            "Privacy & Control:",
            "  - NOTHING is uploaded automatically. All output stays local in data/contributions/.",
            "  - Press ESC or 'q' at any time during recording to stop.",
            "  - You can inspect (vision inspect-contrib <zip>) or delete the .zip file before sharing.",
        ]
    )
    return "\n".join(lines)


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _summarize_gaze_npz(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as data:
        n = int(len(data["target_xy"]))
        stages = data["stage_ids"] if "stage_ids" in data.files else np.zeros(n, dtype=np.int32)
        return {
            "num_samples": n,
            "stages": {
                "static": int(np.sum(stages == 0)),
                "pursuit": int(np.sum(stages == 1)),
                "head_sweep": int(np.sum(stages == 2)),
            },
        }


def _summarize_gestures_npz(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as data:
        labels = data["labels"]
        names = data["class_names"]
        counts = {str(names[i]): int(np.sum(labels == i)) for i in range(len(names))}
        return {
            "num_samples": int(len(labels)),
            "class_counts": counts,
        }


def package_contribution_bundle(
    contrib_dir: Path,
    metadata: ContributorMetadata,
    gaze_path: Path | None = None,
    gestures_path: Path | None = None,
) -> tuple[Path, Path]:
    """Write manifest.json and pack contributed .npz archives into an uncompressed .zip bundle."""
    metadata.validate()

    has_gaze = gaze_path is not None and gaze_path.exists()
    has_gestures = gestures_path is not None and gestures_path.exists()
    if not has_gaze and not has_gestures:
        raise ValueError("At least one existing .npz file (gaze_path or gestures_path) is required.")

    contrib_dir.mkdir(parents=True, exist_ok=True)
    files_manifest: dict[str, Any] = {}
    bundle_sources: list[tuple[str, Path]] = []

    if has_gaze and gaze_path is not None:
        summary = _summarize_gaze_npz(gaze_path)
        files_manifest["gaze.npz"] = {
            "sha256": sha256_file(gaze_path),
            "size_bytes": int(gaze_path.stat().st_size),
            **summary,
        }
        bundle_sources.append(("gaze.npz", gaze_path))

    if has_gestures and gestures_path is not None:
        summary = _summarize_gestures_npz(gestures_path)
        files_manifest["gestures.npz"] = {
            "sha256": sha256_file(gestures_path),
            "size_bytes": int(gestures_path.stat().st_size),
            **summary,
        }
        bundle_sources.append(("gestures.npz", gestures_path))

    manifest = {
        "manifest_version": 1,
        "metadata": metadata.to_dict(),
        "files": files_manifest,
    }
    manifest_path = contrib_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    zip_path = contrib_dir.parent / f"vision_contrib_{metadata.subject_id}.zip"
    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_STORED) as zf:
        zf.write(manifest_path, arcname="manifest.json")
        for arcname, src in bundle_sources:
            zf.write(src, arcname=arcname)

    return manifest_path, zip_path


def _validate_gaze_payload(raw_bytes: bytes) -> int:
    with np.load(io.BytesIO(raw_bytes), allow_pickle=False) as data:
        required = ("eye_a", "eye_b", "face", "meta", "target_xy")
        for key in required:
            if key not in data.files:
                raise ValueError(f"gaze.npz missing required array '{key}'.")
        eye_a = data["eye_a"]
        eye_b = data["eye_b"]
        face = data["face"]
        meta = data["meta"]
        target_xy = data["target_xy"]

        if eye_a.ndim != 3 or eye_b.ndim != 3 or face.ndim != 3:
            raise ValueError("gaze.npz image arrays must be 3-D (N, H, W).")
        if meta.ndim != 2 or meta.shape[1] != 14:
            raise ValueError(f"gaze.npz meta must have shape (N, 14), got {meta.shape}.")
        if target_xy.ndim != 2 or target_xy.shape[1] != 2:
            raise ValueError(f"gaze.npz target_xy must have shape (N, 2), got {target_xy.shape}.")

        n = len(target_xy)
        if not (len(eye_a) == len(eye_b) == len(face) == len(meta) == n):
            raise ValueError("gaze.npz array lengths do not match.")
        if n == 0:
            raise ValueError("gaze.npz contains 0 samples.")
        if np.isnan(meta).any() or np.isnan(target_xy).any():
            raise ValueError("gaze.npz contains NaN values.")
        return int(n)


def _validate_gestures_payload(raw_bytes: bytes) -> int:
    with np.load(io.BytesIO(raw_bytes), allow_pickle=False) as data:
        for key in ("features", "labels"):
            if key not in data.files:
                raise ValueError(f"gestures.npz missing required array '{key}'.")
        features = data["features"]
        labels = data["labels"]
        if features.ndim != 2 or features.shape[1] != 78:
            raise ValueError(f"gestures.npz features must have shape (N, 78), got {features.shape}.")
        if labels.ndim != 1:
            raise ValueError(f"gestures.npz labels must be 1-D, got {labels.shape}.")
        if len(features) != len(labels):
            raise ValueError("gestures.npz features and labels lengths do not match.")
        if len(features) == 0:
            raise ValueError("gestures.npz contains 0 samples.")
        if np.isnan(features).any():
            raise ValueError("gestures.npz features contain NaN values.")
        return int(len(features))


def validate_contribution_bundle(zip_path: Path) -> dict[str, Any]:
    """Validate manifest, consent fields, SHA-256 digests, and numpy schemas inside a bundle .zip."""
    if not zip_path.exists():
        raise ValueError(f"Bundle not found: {zip_path}")

    try:
        zf = zipfile.ZipFile(zip_path, mode="r")
    except zipfile.BadZipFile as exc:
        raise ValueError(f"Corrupted zip archive: {zip_path}") from exc

    with zf:
        names = set(zf.namelist())
        if "manifest.json" not in names:
            raise ValueError("Bundle missing manifest.json.")
        try:
            manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Invalid manifest.json in bundle.") from exc

        meta = manifest.get("metadata")
        files = manifest.get("files")
        if not isinstance(meta, dict) or not isinstance(files, dict) or not files:
            raise ValueError("manifest.json missing metadata or files entries.")

        subject_id = str(meta.get("subject_id", "")).strip()
        consent_version = str(meta.get("consent_version", "")).strip()
        if not subject_id or not consent_version:
            raise ValueError("Bundle missing subject_id or consent_version.")

        gaze_samples = 0
        gesture_samples = 0

        for fname, info in files.items():
            if fname not in names:
                raise ValueError(f"Listed file '{fname}' missing from bundle archive.")
            raw = zf.read(fname)
            actual_sha = hashlib.sha256(raw).hexdigest()
            expected_sha = info.get("sha256")
            if actual_sha != expected_sha:
                raise ValueError(f"SHA-256 mismatch for '{fname}'.")

            if fname == "gaze.npz":
                gaze_samples = _validate_gaze_payload(raw)
            elif fname == "gestures.npz":
                gesture_samples = _validate_gestures_payload(raw)
            else:
                raise ValueError(f"Unexpected payload file '{fname}' in bundle.")

        return {
            "valid": True,
            "subject_id": subject_id,
            "consent_version": consent_version,
            "camera_mount": meta.get("camera_mount", "unknown"),
            "screen_diagonal_inch": float(meta.get("screen_diagonal_inch", 0.0)),
            "screen_width": int(meta.get("screen_width", 0)),
            "screen_height": int(meta.get("screen_height", 0)),
            "glasses": meta.get("glasses", "unknown"),
            "lighting": meta.get("lighting", "unknown"),
            "gaze_samples": gaze_samples,
            "gesture_samples": gesture_samples,
        }
