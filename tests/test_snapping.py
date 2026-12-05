"""Unit tests for Window-Aware Magnetic Snapping."""

from vision.os_backend.base import WindowInfo
from vision.snapping import WindowSnapper


def _sample_windows():
    return [
        # Floating dialog on top
        WindowInfo("0xfloat", "Dialog", "dialog", 400, 300, 300, 200, workspace_id=1, floating=True),
        # Left & right tiled windows with 20px gap
        WindowInfo("0xleft", "Browser", "firefox", 10, 40, 940, 1000, workspace_id=1, focused=True),
        WindowInfo("0xright", "Terminal", "kitty", 970, 40, 940, 1000, workspace_id=1),
    ]


def test_floating_window_wins_overlap():
    snapper = WindowSnapper(snap_margin_px=50.0, hysteresis_ms=150.0)
    res = snapper.update(500.0, 400.0, _sample_windows(), timestamp=0.0)
    assert res.window is not None
    assert res.window.address == "0xfloat"


def test_magnetic_pull_and_hysteresis():
    snapper = WindowSnapper(snap_margin_px=50.0, hysteresis_ms=150.0)
    wins = _sample_windows()[1:]  # only left & right

    # Lock onto left window
    r0 = snapper.update(200.0, 200.0, wins, timestamp=0.0)
    assert r0.window.address == "0xleft"

    # Brief 50ms glance onto right window should NOT break lock
    r1 = snapper.update(1200.0, 200.0, wins, timestamp=0.05)
    assert r1.window.address == "0xleft"

    # Holding gaze on right window past 150ms switches lock cleanly
    r2 = snapper.update(1200.0, 200.0, wins, timestamp=0.22)
    assert r2.window.address == "0xright"
    assert r2.dwell_ms == 0.0

    # Staying on right window accumulates dwell_ms
    r3 = snapper.update(1250.0, 220.0, wins, timestamp=0.72)
    assert r3.window.address == "0xright"
    assert r3.dwell_ms >= 490.0


def test_magnetic_snap_in_gap():
    snapper = WindowSnapper(snap_margin_px=40.0, hysteresis_ms=100.0)
    wins = [WindowInfo("0x1", "App", "app", 100, 100, 400, 400, workspace_id=1)]
    # Point 25px outside left edge should magnetically snap inside window
    r = snapper.update(75.0, 250.0, wins, timestamp=0.0)
    assert r.window is not None
    assert r.window.address == "0x1"
    assert r.snapped_x >= 100.0
