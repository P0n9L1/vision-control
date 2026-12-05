"""Unit tests for 13-point axis-decoupled Leave-One-Point-Out Ridge calibration (v3)."""

from pathlib import Path

import numpy as np

from vision.perception.calibration import CALIBRATION_VERSION, GazeCalibrator, generate_calibration_grid


def test_calibration_fit_predict_decoupling_and_json_roundtrip(tmp_path: Path):
    grid = generate_calibration_grid(1920, 1080)
    assert len(grid) == 13

    rng = np.random.default_rng(7)
    feats, targets, pids = [], [], []
    # Build 10-d decoupled features: 0..4 horizontal, 5..9 vertical + outliers
    for pid, (sx, sy) in enumerate(grid):
        nx = (sx - 960.0) / 960.0
        ny = (sy - 540.0) / 540.0
        for s in range(12):
            noise = 0.005 if s < 10 else 0.15  # 2 outlier frames per point
            f = np.array(
                [
                    nx * 0.4 + rng.normal(0, noise),
                    nx * 0.5 + rng.normal(0, noise),
                    nx * 0.2 + rng.normal(0, noise),
                    nx * 0.2 + rng.normal(0, noise),
                    nx * 0.3 + rng.normal(0, noise),
                    ny * 0.4 + rng.normal(0, noise),
                    ny * 0.5 + rng.normal(0, noise),
                    ny * 0.15 + rng.normal(0, noise),
                    ny * 0.15 + rng.normal(0, noise),
                    ny * 0.3 + rng.normal(0, noise),
                ],
                dtype=np.float64,
            )
            feats.append(f)
            targets.append([float(sx), float(sy)])
            pids.append(pid)

    cal = GazeCalibrator(1920, 1080, feature_mode="gazenet_onnx")
    metrics = cal.fit(np.array(feats), np.array(targets), point_ids=np.array(pids))
    assert metrics.num_samples < len(feats)  # outlier trimming ran
    assert metrics.mean_error_px < 40.0
    assert metrics.mean_error_x_px < 30.0
    assert metrics.mean_error_y_px < 30.0

    # Strict axis decoupling: X weights must be zero on vertical features, and vice versa
    assert np.all(cal._coef_x[5:] == 0.0)
    assert np.all(cal._coef_y[:5] == 0.0)

    save_path = tmp_path / "cal.json"
    cal.save(save_path)
    loaded = GazeCalibrator.load(save_path)
    assert loaded.version == CALIBRATION_VERSION
    assert loaded.feature_mode == "gazenet_onnx"

    p1 = cal.predict(feats[0])
    p2 = loaded.predict(feats[0])
    assert abs(p1[0] - p2[0]) < 1e-6
    assert abs(p1[1] - p2[1]) < 1e-6
