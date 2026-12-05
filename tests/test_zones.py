"""Tests for discrete screen zone grid, probabilistic zone classifier, and session edge calibrator."""

from pathlib import Path

import numpy as np
import pytest

from vision.zones import (
    PersonalSessionCalibrator,
    ZoneGazeClassifier,
    ZoneGrid,
    generate_session_anchor_grid,
    next_grid_preset,
    parse_grid_spec,
)


def test_parse_grid_spec_and_presets():
    assert parse_grid_spec("10x5") == (10, 5)
    assert parse_grid_spec("10×5") == (10, 5)
    assert parse_grid_spec("50") == (10, 5)
    assert parse_grid_spec("24") == (6, 4)
    assert parse_grid_spec("12") == (4, 3)
    assert parse_grid_spec("9") == (3, 3)
    assert parse_grid_spec("6") == (3, 2)
    assert parse_grid_spec("3x2") == (3, 2)

    assert next_grid_preset(6, 4) == (4, 3)
    assert next_grid_preset(3, 2) == (10, 5)
    assert next_grid_preset(10, 5) == (6, 4)

    for bad in ("", "0x5", "10x0", "abc", "1x2x3"):
        with pytest.raises(ValueError):
            parse_grid_spec(bad)


def test_zone_grid_24_and_50_geometry_and_coverage():
    default_grid = ZoneGrid(1920, 1080)
    assert default_grid.cols == 6 and default_grid.rows == 4 and default_grid.count == 24
    assert default_grid.spec == "6x4"

    grid = ZoneGrid(1920, 1080, cols=10, rows=5)
    assert grid.count == 50
    assert grid.spec == "10x5"
    assert [z.zone_id for z in grid.zones] == list(range(50))

    for z in grid.zones:
        assert 0 <= z.x < z.x + z.width <= 1920
        assert 0 <= z.y < z.y + z.height <= 1080
        assert 0.0 < z.norm_cx < 1.0
        assert 0.0 < z.norm_cy < 1.0

    # Last column/row reach right and bottom screen edges cleanly
    assert grid.zones[-1].x + grid.zones[-1].width == 1920
    assert grid.zones[-1].y + grid.zones[-1].height == 1080


def test_zone_classifier_stable_under_jitter_and_fast_saccade():
    grid = ZoneGrid(1920, 1080, cols=6, rows=4)
    clf = ZoneGazeClassifier(grid, switch_dwell_ms=150.0, saccade_dwell_ms=95.0)

    # Lock onto interior zone (col=2, row=1) -> id=8, then inject 30 noisy frames (+/-50px std)
    start_zone = grid.zones[8]
    rng = np.random.default_rng(123)
    t = 0.0
    switches = 0
    prev_id = None
    for _ in range(30):
        rx = start_zone.cx + float(rng.normal(0.0, 50.0))
        ry = start_zone.cy + float(rng.normal(0.0, 45.0))
        upd = clf.update(rx, ry, t)
        if prev_id is not None and upd.zone.zone_id != prev_id:
            switches += 1
        prev_id = upd.zone.zone_id
        t += 1.0 / 30.0

    assert switches == 0
    assert prev_id == 8

    # Saccade 3+ cells away to zone (col=5, row=3) -> id=23: should switch cleanly within <= 250 ms
    target_zone = grid.zones[23]
    switched_at_ms = None
    t_saccade_start = t
    for _ in range(10):
        upd = clf.update(target_zone.cx, target_zone.cy, t)
        if upd.zone.zone_id == 23:
            switched_at_ms = (t - t_saccade_start) * 1000.0
            break
        t += 1.0 / 30.0

    assert switched_at_ms is not None
    assert switched_at_ms <= 250.0


def test_zone_classifier_6x4_unbiased_across_edges_and_center():
    # Even with tight empirical sigmas & HUD padding, uniform-prior debiasing prevents corner dominance
    grid = ZoneGrid(1920, 1080, cols=6, rows=4, pad_x=36, pad_y=64, gap=6)
    clf = ZoneGazeClassifier(grid, sigma_x_norm=0.04, sigma_y_norm=0.05)

    assert clf.sigma_x_norm >= 0.75 / 6 - 1e-6
    assert clf.sigma_y_norm >= 0.75 / 4 - 1e-6

    # Bezel corner (0,0) shouldn't spike near 0.999, and corner zone center stays well-calibrated
    upd_bezel = clf.update(0.0, 0.0, timestamp=0.0)
    assert upd_bezel.zone.zone_id == 0
    assert float(np.max(upd_bezel.probabilities)) < 0.80

    z0 = grid.zones[0]
    clf0 = ZoneGazeClassifier(grid, sigma_x_norm=0.04, sigma_y_norm=0.05)
    upd_corner_center = clf0.update(z0.norm_cx * 1920.0, z0.norm_cy * 1080.0, timestamp=0.0)
    assert upd_corner_center.zone.zone_id == 0
    assert float(np.max(upd_corner_center.probabilities)) < 0.60

    # Moving to interior center zone (col=3, row=2 -> id=15) should lock cleanly on id=15
    clf2 = ZoneGazeClassifier(grid, sigma_x_norm=0.04, sigma_y_norm=0.05)
    z15 = grid.zones[15]
    upd_center = clf2.update(z15.norm_cx * 1920.0, z15.norm_cy * 1080.0, timestamp=0.0)
    assert upd_center.zone.zone_id == 15


def test_personal_session_calibrator_expands_edges_and_roundtrips(tmp_path: Path):
    w, h = 1920, 1080
    anchors = generate_session_anchor_grid(w, h)
    assert len(anchors) == 9

    rng = np.random.default_rng(7)
    raw_pts = []
    tgt_pts = []
    pids = []
    # Mild 18% compression (gain ~1.20x, within [0.85, 1.25]/[0.85, 1.28] physical bounds)
    for pid, (tx, ty) in enumerate(anchors):
        nx, ny = tx / float(w), ty / float(h)
        for _ in range(12):
            cx = 0.5 + (nx - 0.5) * 0.84 + 0.03 + float(rng.normal(0.0, 0.012))
            cy = 0.5 + (ny - 0.5) * 0.82 - 0.04 + float(rng.normal(0.0, 0.012))
            raw_pts.append((cx, cy))
            tgt_pts.append((nx, ny))
            pids.append(pid)

    cal = PersonalSessionCalibrator(screen_width=w, screen_height=h)
    metrics = cal.fit(np.asarray(raw_pts), np.asarray(tgt_pts), np.asarray(pids))

    assert metrics.span_x[0] <= 0.09 and metrics.span_x[1] >= 0.91
    assert metrics.span_y[0] <= 0.12 and metrics.span_y[1] >= 0.88
    assert 0.85 <= metrics.gain_x <= 1.25
    assert 0.85 <= metrics.gain_y <= 1.28
    assert np.isfinite(metrics.mean_error_px) and metrics.mean_error_px < 45.0

    out_path = tmp_path / "personal_session_calibration.json"
    cal.save(out_path)
    loaded = PersonalSessionCalibrator.load(out_path)

    for rx_n, ry_n in ((0.15, 0.12), (0.88, 0.86), (0.51, 0.49)):
        px1, py1 = cal.predict_px(rx_n * w, ry_n * h, w, h)
        px2, py2 = loaded.predict_px(rx_n * w, ry_n * h, w, h)
        assert abs(px1 - px2) < 1e-6
        assert abs(py1 - py2) < 1e-6
        assert 0.0 <= px1 <= w - 1
        assert 0.0 <= py1 <= h - 1


def test_personal_session_calibrator_clamps_extreme_gain():
    w, h = 1920, 1080
    anchors = generate_session_anchor_grid(w, h)
    rng = np.random.default_rng(99)
    raw_pts, tgt_pts, pids = [], [], []
    # Extreme 0.58x Y compression + +0.125 Y shift (same pathology that caused top-row slamming)
    for pid, (tx, ty) in enumerate(anchors):
        nx, ny = tx / float(w), ty / float(h)
        for _ in range(12):
            rx = np.clip((nx - 0.5) * 0.82 + 0.504 + float(rng.normal(0.0, 0.01)), 0.0, 1.0)
            ry = np.clip((ny - 0.5) * 0.58 + 0.625 + float(rng.normal(0.0, 0.02)), 0.0, 1.0)
            raw_pts.append((rx, ry))
            tgt_pts.append((nx, ny))
            pids.append(pid)

    cal = PersonalSessionCalibrator(screen_width=w, screen_height=h)
    metrics = cal.fit(np.asarray(raw_pts), np.asarray(tgt_pts), np.asarray(pids))
    assert metrics.gain_x <= 1.25
    assert metrics.gain_y <= 1.28
    assert abs(metrics.offset_x) <= 0.15
    assert abs(metrics.offset_y) <= 0.15

    # Verify bounded calibration halves top-edge slamming vs unbounded (~35% -> <=18%)
    grid_vals = np.linspace(0.1, 0.9, 25)
    gx, gy = np.meshgrid(grid_vals, grid_vals)
    top_clamp_frac = np.mean([
        cal.predict_px(float(px) * w, float(py) * h, w, h)[1] <= 1.0
        for px, py in zip(gx.ravel(), gy.ravel())
    ])
    assert top_clamp_frac <= 0.18
