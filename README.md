# Vision — Look + Pinch OS Control

Control desktop windows and UI elements with a standard webcam by combining **posture-invariant neural gaze estimation** (`PersonalGazeNet v3`), **Dynamic Window-to-Grid Binding** (`WindowZoneBinder`), **One-Euro + Deadzone temporal filtering**, and **customizable hand micro-gestures** (`GestureNet` + hysteresis state machine).

Supports **Windows 10/11** (native `ctypes` Win32 / DWM / `SendInput` + zero-dependency system tray) and **Linux / Wayland / Hyprland** (automatic **Hyprland 0.57+ Lua IPC** + `ydotool`).

---

## Key Features

- **Desktop Control Center GUI (`vision ui`) & System Tray:**
  - Built-in dark desktop Control Center for configuring gesture bindings, toggling individual gestures on/off, tuning pinch sensitivity, and starting/pausing tracking without editing files manually.
  - Configurable **Window Modes**: `compact_hud` (live preview window), `tray_only` (runs in system tray without clutter), or `headless`.
  - Configurable **Window Behavior**: hide to system tray on close (`close_to_tray`) or minimize (`minimize_to_tray`), keep HUD always on top (`hud_always_on_top`), and exclude Vision Control Center from gaze snapping.
- **Tuned Pinch Detection (`strict` / `balanced` / `sensitive`):**
  - Default `balanced` preset uses `pinch_ratio_enter = 0.27`, a `55 ms` consecutive entry hold filter (`pinch_enter_hold_ms`) to reject 1-frame MediaPipe spikes, and strict neural multi-class gating (`p_pinch >= 0.60`, rejecting idle/fist/palm transitions) while keeping drag hysteresis rock-solid (`pinch_drag_exit_ratio = 0.64` + grace timers).
- **Dynamic Window-to-Grid Binding (`WindowZoneBinder`, default `6x4`):**
  - Quantizes webcam gaze onto a static dwell-filtered zone grid, then maps OS window bounding boxes onto overlapping cells in true active-window Z-order.
- **Customizable Bindings & Disabling Individual Gestures:**
  - Every gesture (`pinch_click`, `double_pinch`, `pinch_drag`, `peace_scroll`, `peace_hold`, `fist_hold`, `palm_swipe_down/left/right`) can be rebound to any action, swapped between **`windows`** and **`hyprland`** presets, or completely **disabled (`none`)** so false triggers are impossible.

---

## Quickstart — Windows 10 / 11

Requires **Windows 10/11** and a webcam.

### Option A: One-command PowerShell setup + double-click launcher
```powershell
cd vision
powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
```
Then launch anytime by double-clicking **`scripts\launch_vision.bat`** or running:
```powershell
uv run vision ui
```

### Option B: Manual CLI
```powershell
uv sync --python 3.12 --extra dev
uv run vision setup-models
uv run vision doctor
uv run vision calibrate
uv run vision ui
```

---

## Quickstart — Linux / Hyprland

Requires **Python 3.11–3.12**, [`uv`](https://docs.astral.sh/uv/), a webcam, and `hyprctl` (plus optional `ydotoold` for pointer clicks/scrolls; all Hyprland window actions work natively via Lua IPC).

```bash
git clone https://github.com/P0n9L1/vision-control.git
cd vision-control
uv sync --python 3.12 --extra dev

uv run vision setup-models
uv run vision doctor
uv run vision test-gaze --window-bind
uv run vision ui
```

Or run headless / HUD directly from CLI:
```bash
uv run vision run --dry-run
uv run vision run
```
HUD hotkeys: `h` hide HUD to tray, `p` pause/resume, `d` dry-run, `t` cursor trace, `f` auto-focus, `m` zones/cursor, `g` cycle grid, `c` recalibrate, `q`/`ESC` quit.

---

## Customizing Bindings, Pinch Sensitivity & Window Behavior

### Desktop GUI
Run `uv run vision ui` (or `uv run vision app`) to configure:
1. **Gesture Bindings tab:** uncheck **Enabled** next to any gesture to disable it (`none`), change its Action dropdown, or switch presets (**Windows Defaults** / **Hyprland Preset** / **Disable All**).
2. **Behavior & Window tab:** choose `window_mode` (`compact_hud`, `tray_only`, `headless`), `close_to_tray`, `minimize_to_tray`, `hud_always_on_top`, and `pinch_sensitivity` (`strict`, `balanced`, `sensitive`).

### CLI Commands
```bash
# Disable a specific gesture (e.g. fist close or pinch drag)
uv run vision bindings --disable fist_hold --disable double_pinch

# Rebind gestures or apply a preset
uv run vision bindings --set palm_swipe_left=workspace_prev --set palm_swipe_right=workspace_next
uv run vision bindings --preset windows
uv run vision bindings --reset

# Tune pinch strictness and open-window behavior (saved in vision_settings.json)
uv run vision settings --pinch-sensitivity strict
uv run vision settings --window-mode tray_only --close-to-tray --always-on-top
uv run vision settings --reset
```

---

## Default Gesture Bindings

| Gesture (`GestureId`) | How to perform | Default Action (`ActionId`) |
| --- | --- | --- |
| `pinch_click` | Quick thumb+index pinch release | `focus_or_click` — Focus looked window (or left-click if already active) |
| `double_pinch` | Two quick pinches in sequence | `double_click` — Focus looked window and double-click |
| `pinch_drag` | Hold pinch + move hand | `move_window` — Grab looked window and drag it with your hand |
| `peace_scroll` | V-sign + move hand up/down | `scroll` — Vertical scroll inside looked window |
| `peace_hold` | Hold steady V-sign (~0.9s) | `toggle_pause` — Pause / resume Vision control |
| `fist_hold` | Hold tight closed fist (~0.85s) | `close_window` — Close looked window |
| `palm_swipe_down` | Open palm crisp swipe down | `minimize_or_restore` — Minimize looked window (or restore on empty desktop) |
| `palm_swipe_left` | Open palm crisp swipe left | `snap_left` — Snap looked window to left half of screen |
| `palm_swipe_right` | Open palm crisp swipe right | `snap_right` — Snap looked window to right half of screen |

---

## Minimized Windows (`restore-minimized`)

- **On Windows 10/11:** `minimize_window` minimizes the window cleanly to the taskbar; `restore_minimized` restores the most recently minimized window and brings it to focus.
- **On Hyprland:** `minimize_window` sends the window to special workspace **`special:vision_minimized`**.

Restore anytime via:
1. Tray menu -> **Restore Minimized Windows** (or **Setup & Tools** tab in `vision ui`)
2. CLI: `uv run vision restore-minimized`
3. Gesture: look at empty desktop and perform `palm_swipe_down`
4. Direct Hyprland command: `hyprctl eval 'hl.dispatch(hl.dsp.workspace.toggle_special("vision_minimized"))'`

---

## Training & Opt-In Dataset Contributions

- Collect personal data: `uv run vision collect-gaze --sessions 6 --head-sweep` and `uv run vision collect-gestures`
- Colab notebooks live in `notebooks/` (`01_train_gazenet_mpiigaze.ipynb`, `03_train_gesturenet.ipynb`, `06_train_personal_gazenet_v3.ipynb`)
- Volunteer anonymized contributions (zero auto-upload, explicit consent): see [CONTRIBUTING_DATA.md](CONTRIBUTING_DATA.md)

---

## Development & Tests

```bash
uv run pytest -v
```
