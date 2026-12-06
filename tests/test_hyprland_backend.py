"""Unit tests for Hyprland JSON parsing and backend behavior."""

from vision.os_backend.hyprland import parse_hyprland_clients, parse_hyprland_monitors


def test_parse_hyprland_monitors():
    raw = [
        {
            "id": 0,
            "name": "DP-1",
            "x": 0,
            "y": 0,
            "width": 2560,
            "height": 1440,
            "scale": 1.25,
            "focused": True,
            "activeWorkspace": {"id": 2, "name": "2"},
        }
    ]
    mons = parse_hyprland_monitors(raw)
    assert len(mons) == 1
    assert mons[0].name == "DP-1"
    assert mons[0].active_workspace_id == 2
    assert mons[0].logical_width == 2048
    assert mons[0].logical_height == 1152


def test_parse_hyprland_clients_filters_and_sorts_floating_first():
    raw = [
        {
            "address": "0x1",
            "mapped": True,
            "hidden": False,
            "at": [0, 0],
            "size": [960, 1080],
            "workspace": {"id": 1},
            "floating": False,
            "focusHistoryID": 1,
            "class": "firefox",
            "title": "Browser",
        },
        {
            "address": "0x2",
            "mapped": True,
            "hidden": False,
            "at": [300, 200],
            "size": [500, 400],
            "workspace": {"id": 1},
            "floating": True,
            "focusHistoryID": 0,
            "class": "kitty",
            "title": "Popup Terminal",
        },
        {
            "address": "0x3",
            "mapped": True,
            "hidden": False,
            "at": [0, 0],
            "size": [500, 500],
            "workspace": {"id": -99},  # special minimized workspace -> ignored
            "floating": False,
            "focusHistoryID": 2,
            "class": "hidden_app",
            "title": "Hidden",
        },
        {
            "address": "0x4",
            "mapped": True,
            "hidden": False,
            "at": [0, 0],
            "size": [800, 600],
            "workspace": {"id": 2},  # inactive workspace -> filtered out
            "floating": False,
            "focusHistoryID": 3,
            "class": "code",
            "title": "Other WS",
        },
    ]
    wins = parse_hyprland_clients(raw, active_workspace_ids={1})
    assert [w.address for w in wins] == ["0x2", "0x1"]
    assert wins[0].floating is True
    assert wins[0].focused is True


def test_parse_hyprland_clients_orders_focused_and_fullscreen_above_inactive():
    raw = [
        {
            "address": "0xfloat_bg",
            "mapped": True,
            "hidden": False,
            "at": [600, 300],
            "size": [400, 300],
            "workspace": {"id": 1},
            "floating": True,
            "fullscreen": 0,
            "focusHistoryID": 1,
            "class": "mpv",
            "title": "Inactive PiP",
        },
        {
            "address": "0xtiled_active",
            "mapped": True,
            "hidden": False,
            "at": [0, 0],
            "size": [1920, 1080],
            "workspace": {"id": 1},
            "floating": False,
            "fullscreen": 0,
            "focusHistoryID": 0,
            "class": "code",
            "title": "Active Editor",
        },
        {
            "address": "0xfs_top",
            "mapped": True,
            "hidden": False,
            "at": [0, 0],
            "size": [1920, 1080],
            "workspace": {"id": 1},
            "floating": False,
            "fullscreen": 1,
            "focusHistoryID": 2,
            "class": "firefox",
            "title": "Fullscreen",
        },
    ]
    wins = parse_hyprland_clients(raw, active_workspace_ids={1})
    assert [w.address for w in wins] == ["0xfs_top", "0xtiled_active", "0xfloat_bg"]


def test_hyprland_backend_lua_ipc_dispatch_commands():
    from vision.os_backend.base import MonitorInfo, WindowInfo
    from vision.os_backend.hyprland import HyprlandBackend

    sent: list[str] = []
    hb = HyprlandBackend(dry_run=False)

    def _fake_ipc(cmd: str, timeout: float = 0.35) -> str:
        sent.append(cmd)
        return "ok"

    hb._ipc_command = _fake_ipc  # type: ignore[method-assign]
    win_tiled = WindowInfo("0xabc", "Term", "foot", 1200, 0, 700, 500, workspace_id=2, floating=False)
    win_float = WindowInfo("0xdef", "Zen", "zen", 1300, 50, 900, 700, workspace_id=2, floating=True)
    mon = MonitorInfo(1, "DP-1", x=1200, y=0, width=1920, height=1080)

    assert hb.focus_window(win_float) is True
    assert hb.move_window(win_tiled, 1350, 120) is True
    assert hb.snap_window_half(win_float, "left", monitor=mon) is True
    assert hb.minimize_window(win_float) is True
    assert hb.close_window(win_float) is True
    assert hb.move_cursor(1800, 400) is True

    assert sent[0] == "/eval local _=1"
    assert any('hl.dsp.focus({ window = "address:0xdef" })' in c for c in sent)
    assert any("hl.dsp.window.bring_to_top()" in c for c in sent)
    assert any('hl.dsp.window.float({ action = "set", window = "address:0xabc" })' in c for c in sent)
    assert any('hl.dsp.window.move({ x = 1350, y = 120, exact = true, window = "address:0xabc" })' in c for c in sent)
    assert any('hl.dsp.window.resize({ x = 948, y = 1032, exact = true, window = "address:0xdef" })' in c for c in sent)
    assert any('hl.dsp.window.move({ workspace = "special:vision_minimized", silent = true, window = "address:0xdef" })' in c for c in sent)
    assert any('hl.dsp.window.close({ window = "address:0xdef" })' in c for c in sent)
    assert any("hl.dsp.cursor.move({ x = 1800, y = 400 })" in c for c in sent)


def test_hyprland_backend_set_window_topmost_by_title_pins_and_unpins():
    import json
    from vision.os_backend.hyprland import HyprlandBackend

    sent: list[str] = []
    hb = HyprlandBackend(dry_run=True)  # Must still manage Vision's own HUD even in dry_run!
    clients_state: list[dict] = [
        {
            "address": "0xhud1",
            "title": "Vision OS Control (q=quit, c=calibrate, p=pause, t=trace)",
            "floating": False,
            "pinned": False,
        }
    ]

    def _fake_ipc(cmd: str, timeout: float = 0.35) -> str:
        sent.append(cmd)
        if cmd == "j/clients":
            return json.dumps(clients_state)
        return "ok"

    hb._ipc_command = _fake_ipc  # type: ignore[method-assign]

    # 1. Enabling topmost on a tiled unpinned HUD floats + pins + raises it
    assert hb.set_window_topmost_by_title("Vision OS Control", True) is True
    assert any('hl.dsp.window.float({ action = "set", window = "address:0xhud1" })' in c for c in sent)
    assert any('hl.dsp.window.pin({ window = "address:0xhud1" })' in c for c in sent)
    assert any('hl.dsp.window.alter_zorder({ mode = "top", window = "address:0xhud1" })' in c for c in sent)

    # 2. Calling topmost=True when already floating & pinned must NOT toggle pin off
    sent.clear()
    clients_state[0]["floating"] = True
    clients_state[0]["pinned"] = True
    assert hb.set_window_topmost_by_title("Vision OS Control", True) is True
    assert not any("hl.dsp.window.pin" in c for c in sent)
    assert any('hl.dsp.window.alter_zorder({ mode = "top", window = "address:0xhud1" })' in c for c in sent)

    # 3. Disabling topmost when pinned toggles pin off once; calling again is a no-op
    sent.clear()
    assert hb.set_window_topmost_by_title("Vision OS Control", False) is True
    assert sum("hl.dsp.window.pin" in c for c in sent) == 1

    sent.clear()
    clients_state[0]["pinned"] = False
    assert hb.set_window_topmost_by_title("Vision OS Control", False) is True
    assert not any("hl.dsp.window.pin" in c for c in sent)

    # 4. Missing window returns False cleanly
    assert hb.set_window_topmost_by_title("NonExistentHUD", True) is False


def test_hyprland_backend_snap_half_toggles_tiled_and_floating_windows():
    from vision.os_backend.base import MonitorInfo, WindowInfo
    from vision.os_backend.hyprland import HyprlandBackend

    sent: list[str] = []
    hb = HyprlandBackend(dry_run=False)
    hb._ipc_command = lambda cmd, timeout=0.35: (sent.append(cmd) or "ok")  # type: ignore[method-assign]

    mon = MonitorInfo(1, "DP-1", x=0, y=0, width=1920, height=1080)
    win_tiled = WindowInfo("0xtile", "Term", "foot", 10, 40, 940, 1030, workspace_id=1, floating=False)
    win_float = WindowInfo("0xflt", "Zen", "zen", 1300, 50, 900, 700, workspace_id=1, floating=True)

    # Tiled window: snap left -> toggle left off restores tiled state via unset float
    assert hb.snap_window_half(win_tiled, "left", monitor=mon) is True
    sent.clear()
    assert hb.snap_window_half(win_tiled, "left", monitor=mon) is True
    assert any('hl.dsp.window.float({ action = "unset", window = "address:0xtile" })' in c for c in sent)

    # Floating window: snap left -> switch right -> toggle right off restores original (1300, 50, 900, 700)
    sent.clear()
    assert hb.snap_window_half(win_float, "left", monitor=mon) is True
    assert hb.snap_window_half(win_float, "right", monitor=mon) is True
    sent.clear()
    assert hb.snap_window_half(win_float, "right", monitor=mon) is True
    assert any('hl.dsp.window.resize({ x = 900, y = 700, exact = true, window = "address:0xflt" })' in c for c in sent)
    assert any('hl.dsp.window.move({ x = 1300, y = 50, exact = true, window = "address:0xflt" })' in c for c in sent)
