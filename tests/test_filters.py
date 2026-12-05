"""Unit tests for One-Euro filter and ScreenGazeFilter."""

import numpy as np

from vision.filters import OneEuroFilter, OneEuroFilter2D, ScreenGazeFilter


def test_one_euro_smooths_jitter_and_tracks_step():
    f = OneEuroFilter(min_cutoff=1.0, beta=0.05)
    rng = np.random.default_rng(0)
    raw = [500.0 + float(rng.normal(0.0, 15.0)) for _ in range(40)]
    filtered = [f(v, i * (1.0 / 30.0)) for i, v in enumerate(raw)]

    assert np.std(filtered[10:]) < np.std(raw[10:])
    assert abs(np.mean(filtered[10:]) - 500.0) < 12.0

    # Large saccade jump should converge quickly
    t = 40 * (1.0 / 30.0)
    for k in range(12):
        val = f(1500.0, t + (k + 1) * (1.0 / 30.0))
    assert val > 1400.0


def test_one_euro_2d_reset():
    f2 = OneEuroFilter2D()
    x1, y1 = f2(100.0, 200.0, 0.0)
    assert (x1, y1) == (100.0, 200.0)
    f2.reset()
    x2, y2 = f2(900.0, 800.0, 1.0)
    assert (x2, y2) == (900.0, 800.0)


def test_screen_gaze_filter_rejects_spikes_and_stays_calm():
    gf = ScreenGazeFilter(1920, 1080, min_cutoff=0.55, beta=1.8, median_window=3)
    dt = 1.0 / 30.0
    # Warm up steady fixation at (960, 540)
    for i in range(10):
        px, py = gf(960.0, 540.0, i * dt)

    # Single-frame 500px spike must be completely rejected by 3-frame median
    px_s, py_s = gf(1460.0, 940.0, 10 * dt)
    assert abs(px_s - 960.0) < 5.0
    assert abs(py_s - 540.0) < 5.0

    # Sustained saccade to (1600, 300) should track rapidly
    for k in range(15):
        px_f, py_f = gf(1600.0, 300.0, (11 + k) * dt)
    assert px_f > 1480.0
    assert py_f < 360.0


def test_screen_gaze_filter_deadzone_suppresses_micro_tremor():
    gf = ScreenGazeFilter(1920, 1080, min_cutoff=0.55, beta=1.8, median_window=1, deadzone_px=26.0)
    dt = 1.0 / 30.0
    p0 = gf(800.0, 500.0, 0.0)
    assert p0 == (800.0, 500.0)

    # Small +/-15 px jitter inside 26 px deadzone barely moves the reticle
    for i in range(1, 15):
        px, py = gf(800.0 + (12.0 if i % 2 == 0 else -12.0), 500.0 + 10.0, i * dt)
    assert abs(px - 800.0) < 6.0
    assert abs(py - 500.0) < 6.0

    # Large jump (>26 px) exits deadzone immediately
    for k in range(15, 30):
        px2, py2 = gf(1200.0, 700.0, k * dt)
    assert px2 > 1100.0 and py2 > 640.0
