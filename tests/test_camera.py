"""Unit tests for V4L2 camera discovery and selection."""

import pytest

from vision.perception.camera import resolve_camera_index


SAMPLE_CAMS = [
    (0, "UVC Camera (046d:0825)"),
    (1, "UVC Camera (046d:0825)"),
    (2, "GENERAL WEBCAM: GENERAL WEBCAM"),
    (3, "GENERAL WEBCAM: GENERAL WEBCAM"),
]


def test_resolve_camera_auto_prefers_general_webcam_capture_node():
    idx, name = resolve_camera_index("auto", cameras=SAMPLE_CAMS)
    assert idx == 2
    assert "GENERAL WEBCAM" in name


def test_resolve_camera_substring_picks_lowest_node():
    idx, name = resolve_camera_index("general webcam", cameras=SAMPLE_CAMS)
    assert idx == 2
    assert "GENERAL WEBCAM" in name


def test_resolve_camera_numeric_string_and_fallback():
    idx, name = resolve_camera_index("0", cameras=SAMPLE_CAMS)
    assert idx == 0
    assert "046d:0825" in name

    idx_fb, _ = resolve_camera_index("auto", cameras=[(0, "Integrated Camera")])
    assert idx_fb == 0

    with pytest.raises(ValueError):
        resolve_camera_index("nonexistent", cameras=SAMPLE_CAMS)
