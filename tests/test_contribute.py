"""Tests for opt-in contributor dataset packaging, validation, and CLI commands."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import pytest
from typer.testing import CliRunner

from vision.cli import app
from vision.perception.contribute import (
    CONSENT_VERSION,
    ContributorMetadata,
    build_consent_text,
    generate_subject_id,
    package_contribution_bundle,
    validate_contribution_bundle,
)


def _write_dummy_gaze_npz(path: Path, n: int = 8, with_nan: bool = False) -> None:
    meta = np.zeros((n, 14), dtype=np.float32)
    if with_nan:
        meta[0, 0] = np.nan
    np.savez_compressed(
        path,
        eye_a=np.zeros((n, 36, 60), dtype=np.uint8),
        eye_b=np.zeros((n, 36, 60), dtype=np.uint8),
        face=np.zeros((n, 64, 64), dtype=np.uint8),
        meta=meta,
        target_xy=np.full((n, 2), 0.5, dtype=np.float32),
        stage_ids=np.zeros((n,), dtype=np.int32),
        session_ids=np.zeros((n,), dtype=np.int32),
        screen_size=np.array([1920, 1080], dtype=np.int32),
        schema_version=np.int32(2),
    )


def _write_dummy_gestures_npz(path: Path, n: int = 10, with_nan: bool = False) -> None:
    features = np.zeros((n, 78), dtype=np.float32)
    if with_nan:
        features[1, 3] = np.nan
    np.savez_compressed(
        path,
        features=features,
        labels=np.arange(n, dtype=np.int64) % 5,
        class_names=np.asarray(["idle_relaxed", "pinch", "fist_close", "open_palm", "peace"]),
    )


def test_contributor_metadata_validation() -> None:
    sid = generate_subject_id()
    assert sid.startswith("subj_")
    meta = ContributorMetadata(
        subject_id=sid,
        camera_mount="top_center",
        screen_diagonal_inch=27.0,
        screen_width=1920,
        screen_height=1080,
        glasses="clear",
        lighting="daylight",
    )
    meta.validate()
    fields = meta.to_npz_fields()
    assert str(fields["subject_id"]) == sid
    assert str(fields["consent_version"]) == CONSENT_VERSION
    assert float(fields["screen_diagonal_inch"]) == pytest.approx(27.0)

    with pytest.raises(ValueError, match="camera_mount"):
        ContributorMetadata(subject_id=sid, camera_mount="ceiling").validate()
    with pytest.raises(ValueError, match="glasses"):
        ContributorMetadata(subject_id=sid, glasses="vr_headset").validate()
    with pytest.raises(ValueError, match="lighting"):
        ContributorMetadata(subject_id=sid, lighting="strobe").validate()
    with pytest.raises(ValueError, match="screen_diagonal_inch"):
        ContributorMetadata(subject_id=sid, screen_diagonal_inch=0.0).validate()


def test_consent_text_scopes() -> None:
    text_gest = build_consent_text(include_gaze=False, include_gestures=True)
    assert "78-d normalized MediaPipe hand skeleton" in text_gest
    assert "[Gaze]" not in text_gest

    text_all = build_consent_text(include_gaze=True, include_gestures=True)
    assert "[Gaze]" in text_all
    assert "[Gestures]" in text_all


def test_package_and_validate_gaze_plus_gestures_bundle(tmp_path: Path) -> None:
    sid = generate_subject_id()
    cdir = tmp_path / sid
    cdir.mkdir(parents=True)
    gaze_p = cdir / "gaze.npz"
    gest_p = cdir / "gestures.npz"
    _write_dummy_gaze_npz(gaze_p, n=12)
    _write_dummy_gestures_npz(gest_p, n=15)

    meta = ContributorMetadata(
        subject_id=sid,
        camera_mount="top_left",
        screen_diagonal_inch=24.5,
        glasses="none",
        lighting="indoor_bright",
    )
    manifest_p, zip_p = package_contribution_bundle(cdir, meta, gaze_path=gaze_p, gestures_path=gest_p)
    assert manifest_p.exists()
    assert zip_p.exists()

    summary = validate_contribution_bundle(zip_p)
    assert summary["valid"] is True
    assert summary["subject_id"] == sid
    assert summary["consent_version"] == CONSENT_VERSION
    assert summary["camera_mount"] == "top_left"
    assert summary["screen_diagonal_inch"] == pytest.approx(24.5)
    assert summary["gaze_samples"] == 12
    assert summary["gesture_samples"] == 15


def test_package_and_validate_gestures_only_bundle(tmp_path: Path) -> None:
    sid = generate_subject_id()
    cdir = tmp_path / sid
    cdir.mkdir(parents=True)
    gest_p = cdir / "gestures.npz"
    _write_dummy_gestures_npz(gest_p, n=20)

    meta = ContributorMetadata(subject_id=sid)
    _, zip_p = package_contribution_bundle(cdir, meta, gaze_path=None, gestures_path=gest_p)

    summary = validate_contribution_bundle(zip_p)
    assert summary["gaze_samples"] == 0
    assert summary["gesture_samples"] == 20


def test_validate_bundle_rejects_corruption_nan_and_missing_consent(tmp_path: Path) -> None:
    sid = generate_subject_id()
    cdir = tmp_path / sid
    cdir.mkdir(parents=True)
    gaze_p = cdir / "gaze.npz"
    gest_p = cdir / "gestures.npz"
    _write_dummy_gaze_npz(gaze_p, n=6)
    _write_dummy_gestures_npz(gest_p, n=8)
    meta = ContributorMetadata(subject_id=sid)
    _, zip_p = package_contribution_bundle(cdir, meta, gaze_path=gaze_p, gestures_path=gest_p)

    # 1) Corrupted SHA-256 hash in manifest
    bad_hash_zip = tmp_path / "bad_hash.zip"
    with zipfile.ZipFile(zip_p, "r") as src, zipfile.ZipFile(bad_hash_zip, "w") as dst:
        for name in src.namelist():
            data = src.read(name)
            if name == "manifest.json":
                obj = json.loads(data.decode("utf-8"))
                obj["files"]["gestures.npz"]["sha256"] = "0" * 64
                data = json.dumps(obj).encode("utf-8")
            dst.writestr(name, data)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        validate_contribution_bundle(bad_hash_zip)

    # 2) Missing consent_version
    no_consent_zip = tmp_path / "no_consent.zip"
    with zipfile.ZipFile(zip_p, "r") as src, zipfile.ZipFile(no_consent_zip, "w") as dst:
        for name in src.namelist():
            data = src.read(name)
            if name == "manifest.json":
                obj = json.loads(data.decode("utf-8"))
                obj["metadata"]["consent_version"] = ""
                data = json.dumps(obj).encode("utf-8")
            dst.writestr(name, data)
    with pytest.raises(ValueError, match="consent_version"):
        validate_contribution_bundle(no_consent_zip)

    # 3) NaNs in gaze meta
    nan_dir = tmp_path / "nan_gaze"
    nan_dir.mkdir(parents=True)
    nan_gaze = nan_dir / "gaze.npz"
    _write_dummy_gaze_npz(nan_gaze, n=6, with_nan=True)
    _, nan_zip = package_contribution_bundle(nan_dir, ContributorMetadata(subject_id="subj_nan"), gaze_path=nan_gaze)
    with pytest.raises(ValueError, match="NaN"):
        validate_contribution_bundle(nan_zip)


def test_cli_contribute_aborts_when_consent_declined() -> None:
    runner = CliRunner()
    res = runner.invoke(app, ["contribute", "--kind", "gestures"], input="no\n")
    assert res.exit_code == 1
    assert "Contribution cancelled" in res.stdout


def test_cli_inspect_contrib_and_restore_minimized(tmp_path: Path) -> None:
    runner = CliRunner()

    sid = "subj_clitest01"
    cdir = tmp_path / sid
    cdir.mkdir(parents=True)
    gest_p = cdir / "gestures.npz"
    _write_dummy_gestures_npz(gest_p, n=10)
    _, zip_p = package_contribution_bundle(cdir, ContributorMetadata(subject_id=sid), gestures_path=gest_p)

    ok_res = runner.invoke(app, ["inspect-contrib", str(zip_p)])
    assert ok_res.exit_code == 0
    assert sid in ok_res.stdout
    assert "OK" in ok_res.stdout

    missing_res = runner.invoke(app, ["inspect-contrib", str(tmp_path / "missing.zip")])
    assert missing_res.exit_code == 1

    restore_res = runner.invoke(app, ["restore-minimized", "--mock"])
    assert restore_res.exit_code == 0
    if sys.platform == "win32":
        assert "Restored last minimized window" in restore_res.stdout
    else:
        assert "special:vision_minimized" in restore_res.stdout
