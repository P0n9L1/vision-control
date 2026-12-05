# Vision — Управление ОС взглядом и жестами (Look + Pinch)

[![CI](https://github.com/P0n9L1/vision-control/actions/workflows/ci.yml/badge.svg)](https://github.com/P0n9L1/vision-control/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![Platforms](https://img.shields.io/badge/platform-Windows%2010%2F11%20%7C%20Linux%20(Hyprland)-0ea5e9)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[English](README.md) | **Русский**

Управление окнами и интерфейсом компьютера с помощью обычной вебкамеры: посмотрите на окно, чтобы выбрать его, и выполните щипок (pinch), свайп или скролл естественными микродвижениями руки.  
Проект объединяет нейросетевую оценку взгляда с инвариантностью к позе (`PersonalGazeNet` / `GazeNet`), Z-order привязку окон к сетке экрана (**Dynamic Window-to-Grid Binding**) и темпоральную фильтрацию жестов (`GestureNet` + гистерезис) для **Windows 10/11** и **Linux / Hyprland**.

```text
Кадр с камеры ─▶ MediaPipe (лицо + рука) ─┬─▶ PersonalGazeNet / GazeNet ─▶ Сетка 6x4 + WindowZoneBinder (Z-order)
                                          │
                                          └─▶ GestureNet + антидребезг/гистерезис ─▶ Настраиваемые бинды ─▶ Windows Win32 / Hyprland Lua IPC
```

---

## Основные возможности

- **Центр управления (`vision ui`) и системный трей:** встроенный графический интерфейс на `tkinter` с кнопками Start/Stop, Pause/Resume, показом/скрытием HUD, чекбоксами **Enabled** для отключения любых жестов, выбором действий из списка, пресетами чувствительности пинча и настройкой поведения окна (`compact_hud`, `tray_only`, `headless`, `close_to_tray`, `minimize_to_tray`, `hud_always_on_top`).
- **Защита от ложных срабатываний пинча:** пресеты чувствительности (`strict`, `balanced`, `sensitive`) с узким порогом входа, фильтром удержания (`55 ms` по умолчанию) от однокадровых скачков MediaPipe и строгим нейросетевым гейтом (`GestureNet`), при этом перетаскивание окна не обрывается благодаря гистерезису отпускания и коротким таймерам удержания.
- **Отключение и переназначение любых биндов:** каждый жест можно привязать к любому действию, переключить между пресетами `windows` и `hyprland` или полностью отключить (`none`) в GUI или CLI.
- **Динамическая привязка окон к сетке (Window-to-Grid Binding):** вероятности взгляда агрегируются по статической сетке (по умолчанию `6x4`), а геометрия открытых окон динамически проецируется на ячейки с учётом активного Z-order (активное окно всегда поверх фоновых).
- **Нативная поддержка двух платформ:**
  - **Windows 10/11:** нативный бэкенд через `ctypes` Win32 / DWM / `SendInput` (Per-Monitor DPI, прилипание к половинам экрана с учётом панели задач, переключение виртуальных рабочих столов, стек восстановления свёрнутых окон, захват камеры через DirectShow и системный трей без лишних зависимостей).
  - **Linux / Wayland / Hyprland:** автоматический **Hyprland `0.57+` Lua IPC** (`hl.dsp.*`) с fallback на классический IPC и `ydotool` для кликов и скролла.

---

## Быстрый старт — Windows 10 / 11

```powershell
git clone https://github.com/P0n9L1/vision-control.git
cd vision-control
powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
```

Дальше запускать приложение можно двойным кликом по **`scripts\launch_vision.bat`** или через терминал:

```powershell
uv run vision calibrate
uv run vision ui
```

---

## Быстрый старт — Linux / Hyprland

Требуется **Python 3.11–3.12**, [`uv`](https://docs.astral.sh/uv/), вебкамера и `hyprctl` (плюс опционально `ydotoold` для кликов мыши и скролла; управление окнами Hyprland работает нативно без него).

```bash
git clone https://github.com/P0n9L1/vision-control.git
cd vision-control
uv sync --python 3.12 --extra dev

uv run vision setup-models
uv run vision doctor
uv run vision test-gaze --window-bind
uv run vision ui
```

Или запуск напрямую через CLI:

```bash
uv run vision run --dry-run
uv run vision run
```

Горячие клавиши в окне HUD: `h` скрыть HUD в трей · `p` пауза/продолжить · `d` dry-run · `t` движение курсора взглядом · `f` автофокус · `m` режим `zones`/`cursor` · `g` переключить сетку · `c` калибровка · `q` / `ESC` выход.

---

## Настройка биндов, чувствительности пинча и поведения окна

### Через графический интерфейс (`vision ui`)
- **Вкладка Gesture Bindings:** включайте/отключайте отдельные жесты галочкой **Enabled**, выбирайте действия из выпадающего списка или применяйте пресеты (**Windows Defaults** / **Hyprland Preset** / **Disable All**, сохраняется в `gesture_bindings.json`).
- **Вкладка Behavior & Window:** настраивайте `window_mode` (`compact_hud`, `tray_only`, `headless`), `close_to_tray`, `minimize_to_tray`, `hud_always_on_top`, `exclude_app_window_from_gaze` и `pinch_sensitivity` (`strict`, `balanced`, `sensitive`) (`vision_settings.json`).

### Через CLI

```bash
# Полностью отключить ненужные жесты (действие = none)
uv run vision bindings --disable fist_hold --disable double_pinch

# Назначить свои действия или переключить пресет
uv run vision bindings --set palm_swipe_left=workspace_prev --set palm_swipe_right=workspace_next
uv run vision bindings --preset windows
uv run vision bindings --reset

# Настроить строгость пинча и поведение окна / трея
uv run vision settings --pinch-sensitivity strict
uv run vision settings --window-mode tray_only --close-to-tray --always-on-top
uv run vision settings --reset
```

### Жесты и действия по умолчанию

| Жест | Как выполнить | Действие по умолчанию |
| --- | --- | --- |
| `pinch_click` | Быстрый щипок большим и указательным пальцем | `focus_or_click` — сфокусировать окно (или клик, если уже активно) |
| `double_pinch` | Два быстрых щипка подряд | `double_click` — сфокусировать окно и сделать двойной клик |
| `pinch_drag` | Зажать щипок и двигать руку | `move_window` — перетащить выбранное окно движением руки |
| `peace_scroll` | Знак V (два пальца) + движение вверх/вниз | `scroll` — вертикальный скролл в окне под взглядом |
| `peace_hold` | Удерживать знак V (~0.9 с) | `toggle_pause` — пауза / возобновление управления |
| `fist_hold` | Плотно сжать кулак (~0.85 с) | `close_window` — закрыть выбранное окно |
| `palm_swipe_down` | Чёткий взмах открытой ладонью вниз | `minimize_or_restore` — свернуть окно (или вернуть свёрнутые на пустом столе) |
| `palm_swipe_left` | Чёткий взмах открытой ладонью влево | `snap_left` — прикрепить окно к левой половине экрана |
| `palm_swipe_right` | Чёткий взмах открытой ладонью вправо | `snap_right` — прикрепить окно к правой половине экрана |

---

## Где искать свёрнутые окна (`restore-minimized`)

- **Windows 10/11:** окна сворачиваются на панель задач; восстановление возвращает последнее свёрнутое окно.
- **Hyprland:** окно тихо переносится в специальный рабочий стол **`special:vision_minimized`**.

Вернуть окна можно любым способом:
1. В трее -> **Restore Minimized Windows** (или на вкладке **Setup & Tools** в `vision ui`);
2. Командой `uv run vision restore-minimized`;
3. Посмотреть на пустое место рабочего стола и сделать жест `palm_swipe_down`;
4. Напрямую через Hyprland 0.57+:
   ```bash
   hyprctl eval 'hl.dispatch(hl.dsp.workspace.toggle_special("vision_minimized"))'
   ```

---

## Структура репозитория

```text
vision-control/
├── src/vision/
│   ├── app_gui.py            # Центр управления (tkinter) и фоновая сессия
│   ├── bindings.py           # Настраиваемые бинды жестов и пресеты
│   ├── cli.py                # CLI-команды (ui, run, calibrate, settings, bindings, ...)
│   ├── config.py             # Конфигурация порогов и путей
│   ├── controller.py         # Контроллер взгляда, жестов и действий ОС
│   ├── settings.py           # Пользовательские настройки (vision_settings.json)
│   ├── tray.py               # Иконка и меню системного трея (pystray + Win32 fallback)
│   ├── window_zones.py       # Привязка окон к сетке с учётом Z-order
│   ├── os_backend/           # WindowsBackend (Win32), HyprlandBackend (Lua IPC), MockOSBackend
│   └── perception/           # MediaPipe, GazeNet, GestureNet, сбор датасетов, contribute
├── training/                 # Ноутбуки Google Colab для обучения моделей
│   ├── 01_train_gazenet_mpiigaze.ipynb
│   ├── 02_train_personal_gazenet.ipynb
│   └── 03_train_gesturenet.ipynb
├── scripts/                  # Скрипты установки и запуска для Windows
├── tests/                    # Автотесты (pytest)
├── CONTRIBUTING_DATA.md      # Инструкция по добровольному сбору датасета
└── pyproject.toml
```

---

## Обучение своих моделей и сбор датасета от добровольцев

1. Сбор локальных данных (никуда не отправляются и не попадают в git):
   - взгляд (6 поз + движения головы): `uv run vision collect-gaze --sessions 6 --head-sweep`
   - жесты руки (5 классов, только 78-d скелет без фото): `uv run vision collect-gestures`
2. Обучение ONNX-весов в Google Colab через ноутбуки из `training/` (готовые `.onnx` файлы кладутся в `models/`).
3. Добровольцы могут записать локальный анонимный архив жестов (без картинок) или взгляда (с метаданными камеры и монитора): см. [CONTRIBUTING_DATA.md](CONTRIBUTING_DATA.md) (`uv run vision contribute`).

---

## Тестирование и лицензия

```bash
uv run pytest -v
```

Проект распространяется под лицензией [MIT](LICENSE).
