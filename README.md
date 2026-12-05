# Vision — Look + Pinch OS Control

[![CI](https://github.com/P0n9L1/vision-control/actions/workflows/ci.yml/badge.svg)](https://github.com/P0n9L1/vision-control/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![Platforms](https://img.shields.io/badge/platform-Windows%2010%2F11%20%7C%20Linux%20(Hyprland)-0ea5e9)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**English** | [Русский](README.ru.md)

Hands-free desktop window management powered by a standard webcam — look at a window to select it, and pinch, swipe, or scroll with natural hand micro-gestures.  
Combines posture-invariant neural gaze estimation (`PersonalGazeNet` / `GazeNet`), Z-order-aware **Dynamic Window-to-Grid Binding**, and temporal hand gesture filtering (`GestureNet` + hysteresis state machine) on **Windows 10/11** and **Linux / Hyprland**.

```text
Webcam Frame ─▶ MediaPipe Face + Hand ─┬─▶ PersonalGazeNet / GazeNet ─▶ 6x4 Zone Grid + WindowZoneBinder (Z-order)
                                       │
                                       └─▶ GestureNet + Debounce/Hysteresis ─▶ Customizable Bindings ─▶ Windows Win32 / Hyprland Lua IPC
```

---

## Key Features

- **Desktop Control Center (`vision ui`) & System Tray:** Built-in `tkinter` Control Center with live Start/Stop, Pause/Resume, HUD toggle, per-gesture Enable/Disable checkboxes, action dropdowns, pinch sensitivity presets, and configurable window behavior (`compact_hud`, `tray_only`, `headless`, `close_to_tray`, `minimize_to_tray`, `hud_always_on_top`).
- **False-Positive Resistant Pinch Detection:** Configurable sensitivity presets (`strict`, `balanced`, `sensitive`) combining a tight entry threshold, consecutive entry hold filter (`55 ms` default) to drop 1-frame MediaPipe jitter, and neural multi-class gating (`GestureNet`), while keeping mid-drag release hysteresis rock-solid.
- **Per-Gesture Disabling & Rebinding:** Every gesture can be mapped to any action, switched between `windows` and `hyprland` presets, or disabled completely (`none`) via the GUI or CLI.
- **Dynamic Window-to-Grid Binding:** Aggregates gaze probabilities across a static dwell-filtered grid (default `6x4`) and maps each OS window's footprint in true foreground-first Z-order.
- **Cross-Platform Backends:**
  - **Windows 10/11:** Native `ctypes` Win32 / DWM / `SendInput` backend (Per-Monitor DPI aware, taskbar-aware left/right snapping, virtual desktop switching, LIFO restore for minimized windows, DirectShow camera probe, and zero-dependency system tray fallback).
  - **Linux / Wayland / Hyprland:** Automatic Hyprland `0.57+` Lua IPC (`hl.dsp.*`) with legacy IPC fallback and `ydotool` pointer/scroll dispatch.

---

## Quickstart — Windows 10 / 11

```powershell
git clone https://github.com/P0n9L1/vision-control.git
cd vision-control
powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
```

Then launch anytime by double-clicking **`scripts\launch_vision.bat`** or running:

```powershell
uv run vision calibrate
uv run vision ui
```

---

## Quickstart — Linux / Hyprland

Requires **Python 3.11–3.12**, [`uv`](https://docs.astral.sh/uv/), a webcam, and `hyprctl` (plus optional `ydotoold` for mouse clicks and scrolling; Hyprland window actions work natively without it).

```bash
git clone https://github.com/P0n9L1/vision-control.git
cd vision-control
uv sync --python 3.12 --extra dev

uv run vision setup-models
uv run vision doctor
uv run vision test-gaze --window-bind
uv run vision ui
```

Or run directly in CLI mode:

```bash
uv run vision run --dry-run
uv run vision run
```

HUD hotkeys: `h` hide HUD to tray · `p` pause/resume · `d` dry-run · `t` cursor trace · `f` auto-focus · `m` zones/cursor · `g` cycle grid · `c` recalibrate · `q` / `ESC` quit.

---

## Customizing Bindings, Pinch Sensitivity & Window Behavior

### Desktop GUI (`vision ui`)
- **Gesture Bindings tab:** toggle individual gestures on/off with **Enabled**, pick actions from the dropdown, or load **Windows Defaults** / **Hyprland Preset** / **Disable All** (`gesture_bindings.json`).
- **Behavior & Window tab:** set `window_mode` (`compact_hud`, `tray_only`, `headless`), `close_to_tray`, `minimize_to_tray`, `hud_always_on_top`, `exclude_app_window_from_gaze`, and `pinch_sensitivity` (`strict`, `balanced`, `sensitive`) (`vision_settings.json`).

### CLI Commands

```bash
# Disable specific gestures so they never fire
uv run vision bindings --disable fist_hold --disable double_pinch

# Customize actions or switch preset
uv run vision bindings --set palm_swipe_left=workspace_prev --set palm_swipe_right=workspace_next
uv run vision bindings --preset windows
uv run vision bindings --reset

# Tune pinch strictness and window/tray behavior
uv run vision settings --pinch-sensitivity strict
uv run vision settings --window-mode tray_only --close-to-tray --always-on-top
uv run vision settings --reset
```

### Default Gesture Bindings

| Gesture | How to perform | Default Action |
| --- | --- | --- |
| `pinch_click` | Quick thumb + index pinch release | `focus_or_click` — Focus window under gaze (or click if focused) |
| `double_pinch` | Two quick pinches in sequence | `double_click` — Focus window and double-click |
| `pinch_drag` | Hold pinch + move hand | `move_window` — Drag looked window directly with hand |
| `peace_scroll` | V-sign + move hand up/down | `scroll` — Vertical scroll inside looked window |
| `peace_hold` | Hold steady V-sign (~0.9 s) | `toggle_pause` — Pause / resume Vision control |
| `fist_hold` | Hold tight closed fist (~0.85 s) | `close_window` — Close looked window |
| `palm_swipe_down` | Open palm crisp swipe down | `minimize_or_restore` — Minimize window (or restore on empty desktop) |
| `palm_swipe_left` | Open palm crisp swipe left | `snap_left` — Snap window to left half of screen |
| `palm_swipe_right` | Open palm crisp swipe right | `snap_right` — Snap window to right half of screen |

---

## Minimized Windows (`restore-minimized`)

- **Windows 10/11:** minimizes to taskbar cleanly; restores the most recently minimized window on LIFO order.
- **Hyprland:** moves the window silently to special workspace `special:vision_minimized`.

Restore anytime via tray menu **Restore Minimized Windows**, CLI `uv run vision restore-minimized`, looking at empty desktop + `palm_swipe_down`, or:

```bash
hyprctl eval 'hl.dispatch(hl.dsp.workspace.toggle_special("vision_minimized"))'
```

---

## Project Layout

```text
vision-control/
├── src/vision/
│   ├── app_gui.py            # Desktop Control Center (tkinter) & runtime loop
│   ├── bindings.py           # Customizable gesture -> action mapping & presets
│   ├── cli.py                # Typer CLI commands (ui, run, calibrate, settings, bindings, ...)
│   ├── controller.py         # Gaze target + gesture action dispatcher
│   ├── settings.py           # Persistent user settings (vision_settings.json)
│   ├── tray.py               # System tray controller (pystray + Win32 fallback)
│   ├── window_zones.py       # Dynamic Z-order window-to-grid binding
│   ├── os_backend/           # WindowsBackend (Win32), HyprlandBackend (Lua IPC), MockOSBackend
│   └── perception/           # MediaPipe tracker, GazeNet, GestureNet, collector, contribute
├── training/
│   ├── 01_train_gazenet_mpiigaze.ipynb
│   ├── 02_train_personal_gazenet.ipynb
│   └── 03_train_gesturenet.ipynb
├── scripts/                  # setup_windows.ps1, launch_vision.bat
├── tests/                    # Automated pytest suite
├── CONTRIBUTING_DATA.md      # Opt-in anonymized dataset contribution guide
└── pyproject.toml
```

---

## Training Your Own Models & Opt-In Data Contributions

1. Record local datasets (never uploaded or tracked in git):
   - Gaze (multi-posture + head-motion sweep): `uv run vision collect-gaze --sessions 6 --head-sweep`
   - Hand gestures (5 classes, `78-d` skeleton only): `uv run vision collect-gestures`
2. Train ONNX weights on Google Colab using the notebooks in `training/` and drop the exported `.onnx` files into `models/`.
3. Want to contribute anonymized gesture or setup-tagged gaze bundles locally? See [CONTRIBUTING_DATA.md](CONTRIBUTING_DATA.md) (`uv run vision contribute`).

---

## Development & Tests

```bash
uv run pytest -v
```

Licensed under the [MIT License](LICENSE).
