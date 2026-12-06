"""Hyprland Wayland OS backend using direct UNIX socket IPC + ydotool."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
from typing import Any

from vision.os_backend.base import MonitorInfo, OSBackend, WindowInfo


MINIMIZED_SPECIAL_WS = "special:vision_minimized"


def find_ydotool_socket() -> Path | None:
    """Locate active ydotool UNIX socket across env override, XDG runtime dir, and /tmp."""
    candidates: list[Path] = []
    env_sock = os.environ.get("YDOTOOL_SOCKET")
    if env_sock:
        candidates.append(Path(env_sock))
    if hasattr(os, "getuid"):
        candidates.append(Path(f"/run/user/{os.getuid()}/.ydotool_socket"))
    candidates.append(Path("/tmp/.ydotool_socket"))
    for p in candidates:
        if p.exists():
            return p
    return None


def parse_hyprland_monitors(raw: list[dict[str, Any]]) -> list[MonitorInfo]:
    monitors: list[MonitorInfo] = []
    for item in raw:
        active_ws = item.get("activeWorkspace") or {}
        monitors.append(
            MonitorInfo(
                id=int(item.get("id", 0)),
                name=str(item.get("name", "")),
                x=int(item.get("x", 0)),
                y=int(item.get("y", 0)),
                width=int(item.get("width", 1920)),
                height=int(item.get("height", 1080)),
                scale=float(item.get("scale", 1.0) or 1.0),
                focused=bool(item.get("focused", False)),
                active_workspace_id=int(active_ws.get("id", 1)),
            )
        )
    return monitors


def parse_hyprland_clients(
    raw: list[dict[str, Any]],
    active_workspace_ids: set[int] | None = None,
) -> list[WindowInfo]:
    ranked: list[tuple[bool, bool, bool, bool, int, WindowInfo]] = []
    for item in raw:
        if not item.get("mapped", True) or item.get("hidden", False):
            continue
        ws = item.get("workspace") or {}
        ws_id = int(ws.get("id", -1))
        if ws_id <= 0:
            # Skip special / hidden workspaces
            continue
        if active_workspace_ids is not None and ws_id not in active_workspace_ids:
            continue

        at = item.get("at") or [0, 0]
        size = item.get("size") or [0, 0]
        w, h = int(size[0]), int(size[1])
        if w <= 1 or h <= 1:
            continue

        focus_hist = int(item.get("focusHistoryID", 999))
        is_fullscreen = int(item.get("fullscreen", 0) or 0) > 0
        is_pinned = bool(item.get("pinned", False))
        win = WindowInfo(
            address=str(item.get("address", "")),
            title=str(item.get("title", "")),
            app_class=str(item.get("class", "")),
            x=int(at[0]),
            y=int(at[1]),
            width=w,
            height=h,
            workspace_id=ws_id,
            focused=(focus_hist == 0),
            floating=bool(item.get("floating", False)),
            mapped=True,
            monitor_id=int(item.get("monitor", 0)),
            focus_history_id=focus_hist,
        )
        ranked.append((not is_fullscreen, not is_pinned, not win.focused, not win.floating, win.focus_history_id, win))

    # Stack order: fullscreen -> pinned -> active focused -> floating -> recent focus history
    ranked.sort(key=lambda entry: entry[:5])
    return [entry[5] for entry in ranked]


class HyprlandBackend(OSBackend):
    """Low-latency Hyprland IPC backend with ydotool pointer/click support."""

    def __init__(self, dry_run: bool = False) -> None:
        self.dry_run = dry_run
        self._socket_path = self._resolve_socket_path()
        self._hyprctl = shutil.which("hyprctl")
        self._ydotool = shutil.which("ydotool")
        self._use_lua_ipc: bool | None = None
        self._snap_state: dict[str, tuple[str, int, int, int, int, bool]] = {}

    @staticmethod
    def _resolve_socket_path() -> Path | None:
        sig = os.environ.get("HYPRLAND_INSTANCE_SIGNATURE")
        if not sig:
            return None
        xdg = os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
        candidate = Path(xdg) / "hypr" / sig / ".socket.sock"
        if candidate.exists():
            return candidate
        legacy = Path("/tmp/hypr") / sig / ".socket.sock"
        return legacy if legacy.exists() else None

    def _ipc_command(self, cmd: str, timeout: float = 0.35) -> str | None:
        """Send raw command over Hyprland UNIX socket (sub-millisecond)."""
        if self._socket_path is not None:
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                    sock.settimeout(timeout)
                    sock.connect(str(self._socket_path))
                    sock.sendall(cmd.encode("utf-8"))
                    chunks: list[bytes] = []
                    while True:
                        data = sock.recv(65536)
                        if not data:
                            break
                        chunks.append(data)
                return b"".join(chunks).decode("utf-8", errors="replace")
            except OSError:
                pass

        # Fallback to hyprctl CLI
        if not self._hyprctl:
            return None
        args = [self._hyprctl]
        if cmd.startswith("j/"):
            args.extend(["-j", *cmd[2:].split()])
        elif cmd.startswith("/"):
            args.extend(cmd[1:].split(" ", 2))
        else:
            args.extend(cmd.split())
        try:
            res = subprocess.run(args, capture_output=True, text=True, timeout=1.0, check=False)
            return res.stdout if res.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            return None

    def _is_lua_ipc(self) -> bool:
        """Detect Hyprland 0.57+ Lua dispatcher API (/eval hl.dispatch(...))."""
        if self._use_lua_ipc is None:
            resp = self._ipc_command("/eval local _=1")
            self._use_lua_ipc = resp is not None and resp.strip().lower() == "ok"
        return self._use_lua_ipc

    def _eval_dispatch(self, lua_dispatcher_expr: str) -> bool:
        if self.dry_run:
            return True
        resp = self._ipc_command(f"/eval hl.dispatch({lua_dispatcher_expr})")
        return resp is not None and resp.strip().lower() == "ok"

    def _dispatch(self, dispatcher: str, arg: str = "") -> bool:
        if self.dry_run:
            return True
        cmd = f"/dispatch {dispatcher} {arg}".strip()
        resp = self._ipc_command(cmd)
        return resp is not None and "ok" in resp.lower()

    def _run_ydotool(self, args: list[str]) -> bool:
        if self.dry_run:
            return True
        if not self._ydotool:
            return False
        sock = find_ydotool_socket()
        env = {**os.environ, "YDOTOOL_SOCKET": str(sock)} if sock is not None else None
        try:
            res = subprocess.run(
                [self._ydotool, *args],
                env=env,
                capture_output=True,
                text=True,
                timeout=1.0,
                check=False,
            )
            return res.returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False

    def is_available(self) -> bool:
        return self._ipc_command("j/version") is not None

    def get_monitors(self) -> list[MonitorInfo]:
        raw = self._ipc_command("j/monitors")
        if not raw:
            return []
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return []
        return parse_hyprland_monitors(data)

    def get_windows(self, active_workspace_only: bool = True) -> list[WindowInfo]:
        active_ws_ids: set[int] | None = None
        if active_workspace_only:
            monitors = self.get_monitors()
            if monitors:
                active_ws_ids = {m.active_workspace_id for m in monitors}
        raw = self._ipc_command("j/clients")
        if not raw:
            return []
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return []
        return parse_hyprland_clients(data, active_workspace_ids=active_ws_ids)

    def get_cursor_position(self) -> tuple[float, float] | None:
        raw = self._ipc_command("j/cursorpos")
        if not raw:
            return None
        try:
            data = json.loads(raw)
            return float(data["x"]), float(data["y"])
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            return None

    def focus_window(self, window: WindowInfo) -> bool:
        if self._is_lua_ipc():
            ok = self._eval_dispatch(f'hl.dsp.focus({{ window = "address:{window.address}" }})')
            if ok and window.floating:
                self._eval_dispatch("hl.dsp.window.bring_to_top()")
            return ok
        ok = self._dispatch("focuswindow", f"address:{window.address}")
        if ok and window.floating:
            self._dispatch("alterzorder", f"top,address:{window.address}")
        return ok

    def minimize_window(self, window: WindowInfo) -> bool:
        if self._is_lua_ipc():
            return self._eval_dispatch(
                f'hl.dsp.window.move({{ workspace = "{MINIMIZED_SPECIAL_WS}", silent = true, window = "address:{window.address}" }})'
            )
        return self._dispatch(
            "movetoworkspacesilent",
            f"{MINIMIZED_SPECIAL_WS},address:{window.address}",
        )

    def restore_minimized(self) -> bool:
        if self._is_lua_ipc():
            return self._eval_dispatch('hl.dsp.workspace.toggle_special("vision_minimized")')
        return self._dispatch("togglespecialworkspace", "vision_minimized")

    def close_window(self, window: WindowInfo) -> bool:
        self._snap_state.pop(window.address, None)
        if self._is_lua_ipc():
            return self._eval_dispatch(f'hl.dsp.window.close({{ window = "address:{window.address}" }})')
        return self._dispatch("closewindow", f"address:{window.address}")

    def toggle_fullscreen(self, window: WindowInfo) -> bool:
        self._snap_state.pop(window.address, None)
        if self._is_lua_ipc():
            return self._eval_dispatch(
                f'hl.dsp.window.fullscreen({{ mode = 1, window = "address:{window.address}" }})'
            )
        if not self.focus_window(window):
            return False
        return self._dispatch("fullscreen", "1")

    def move_window(self, window: WindowInfo, x: int, y: int) -> bool:
        self._snap_state.pop(window.address, None)
        if self._is_lua_ipc():
            if not window.floating:
                self._eval_dispatch(
                    f'hl.dsp.window.float({{ action = "set", window = "address:{window.address}" }})'
                )
            return self._eval_dispatch(
                f'hl.dsp.window.move({{ x = {int(x)}, y = {int(y)}, exact = true, window = "address:{window.address}" }})'
            )
        if not window.floating:
            self._dispatch("setfloating", f"address:{window.address}")
        return self._dispatch("movewindowpixel", f"exact {int(x)} {int(y)},address:{window.address}")

    def snap_window_half(
        self,
        window: WindowInfo,
        side: str,
        monitor: MonitorInfo | None = None,
    ) -> bool:
        prev = self._snap_state.get(window.address)
        if prev is not None and prev[0] == side:
            _, orig_x, orig_y, orig_w, orig_h, orig_floating = self._snap_state.pop(window.address)
            if not orig_floating:
                if self._is_lua_ipc():
                    ok = self._eval_dispatch(
                        f'hl.dsp.window.float({{ action = "unset", window = "address:{window.address}" }})'
                    )
                    if not ok:
                        ok = self._eval_dispatch(
                            f'hl.dsp.window.float({{ action = "toggle", window = "address:{window.address}" }})'
                        )
                    if ok:
                        self._eval_dispatch(f'hl.dsp.focus({{ window = "address:{window.address}" }})')
                    return ok
                return self._dispatch("settiled", f"address:{window.address}")

            if self._is_lua_ipc():
                ok_sz = self._eval_dispatch(
                    f'hl.dsp.window.resize({{ x = {orig_w}, y = {orig_h}, exact = true, window = "address:{window.address}" }})'
                )
                ok_mv = self._eval_dispatch(
                    f'hl.dsp.window.move({{ x = {orig_x}, y = {orig_y}, exact = true, window = "address:{window.address}" }})'
                )
                self._eval_dispatch(f'hl.dsp.focus({{ window = "address:{window.address}" }})')
                return ok_sz and ok_mv
            ok_sz = self._dispatch("resizewindowpixel", f"exact {orig_w} {orig_h},address:{window.address}")
            ok_mv = self._dispatch("movewindowpixel", f"exact {orig_x} {orig_y},address:{window.address}")
            return ok_sz and ok_mv

        next_state = (
            (side, prev[1], prev[2], prev[3], prev[4], prev[5])
            if prev is not None
            else (side, window.x, window.y, window.width, window.height, window.floating)
        )
        mon = monitor or self.get_primary_monitor()
        gap = 8
        top_gap = 40
        hw = max(100, (mon.logical_width - 3 * gap) // 2)
        hh = max(100, mon.logical_height - top_gap - gap)
        tx = mon.x + (gap if side == "left" else 2 * gap + hw)
        ty = mon.y + top_gap
        if self._is_lua_ipc():
            if not window.floating:
                self._eval_dispatch(
                    f'hl.dsp.window.float({{ action = "set", window = "address:{window.address}" }})'
                )
            ok_sz = self._eval_dispatch(
                f'hl.dsp.window.resize({{ x = {hw}, y = {hh}, exact = true, window = "address:{window.address}" }})'
            )
            ok_mv = self._eval_dispatch(
                f'hl.dsp.window.move({{ x = {tx}, y = {ty}, exact = true, window = "address:{window.address}" }})'
            )
            self._eval_dispatch(f'hl.dsp.focus({{ window = "address:{window.address}" }})')
            if ok_sz and ok_mv:
                self._snap_state[window.address] = next_state
            return ok_sz and ok_mv
        if not window.floating:
            self._dispatch("setfloating", f"address:{window.address}")
        ok_sz = self._dispatch("resizewindowpixel", f"exact {hw} {hh},address:{window.address}")
        ok_mv = self._dispatch("movewindowpixel", f"exact {tx} {ty},address:{window.address}")
        if ok_sz and ok_mv:
            self._snap_state[window.address] = next_state
        return ok_sz and ok_mv

    def ensure_fullscreen_by_title(self, title_prefix: str) -> bool:
        """Force an own UI window (e.g. calibration) into true Hyprland fullscreen."""
        raw = self._ipc_command("j/clients")
        if not raw:
            return False
        try:
            clients = json.loads(raw)
        except json.JSONDecodeError:
            return False

        for item in clients:
            title = str(item.get("title", ""))
            if title.startswith(title_prefix):
                addr = str(item.get("address", ""))
                if not addr:
                    return False
                if int(item.get("fullscreen", 0) or 0) == 0:
                    if self._is_lua_ipc():
                        self._eval_dispatch(f'hl.dsp.focus({{ window = "address:{addr}" }})')
                        self._eval_dispatch(
                            f'hl.dsp.window.fullscreen({{ mode = 0, window = "address:{addr}" }})'
                        )
                    else:
                        self._ipc_command(f"/dispatch focuswindow address:{addr}")
                        self._ipc_command("/dispatch fullscreen 0")
                return True
        return False

    def set_window_topmost_by_title(self, title_prefix: str, topmost: bool) -> bool:
        """Float + pin (or unpin) Vision's own HUD window on Hyprland by title prefix."""
        raw = self._ipc_command("j/clients")
        if not raw:
            return False
        try:
            clients = json.loads(raw)
        except json.JSONDecodeError:
            return False

        for item in clients:
            title = str(item.get("title", ""))
            if title.startswith(title_prefix):
                addr = str(item.get("address", ""))
                if not addr:
                    return False
                is_floating = bool(item.get("floating", False))
                is_pinned = bool(item.get("pinned", False))
                if self._is_lua_ipc():
                    if topmost:
                        if not is_floating:
                            self._ipc_command(
                                f'/eval hl.dispatch(hl.dsp.window.float({{ action = "set", window = "address:{addr}" }}))'
                            )
                        if not is_pinned:
                            self._ipc_command(
                                f'/eval hl.dispatch(hl.dsp.window.pin({{ window = "address:{addr}" }}))'
                            )
                        self._ipc_command(
                            f'/eval hl.dispatch(hl.dsp.window.alter_zorder({{ mode = "top", window = "address:{addr}" }}))'
                        )
                    elif is_pinned:
                        self._ipc_command(
                            f'/eval hl.dispatch(hl.dsp.window.pin({{ window = "address:{addr}" }}))'
                        )
                else:
                    if topmost:
                        if not is_floating:
                            self._ipc_command(f"/dispatch setfloating address:{addr}")
                        if not is_pinned:
                            self._ipc_command(f"/dispatch pin address:{addr}")
                    elif is_pinned:
                        self._ipc_command(f"/dispatch pin address:{addr}")
                return True
        return False

    def move_cursor(self, x: int, y: int) -> bool:
        if self._is_lua_ipc():
            return self._eval_dispatch(f"hl.dsp.cursor.move({{ x = {int(x)}, y = {int(y)} }})")
        return self._dispatch("movecursor", f"{int(x)} {int(y)}")

    def click(self, button: str = "left", double: bool = False) -> bool:
        # ydotool v1.x hex codes: 0xC0 = left click (down+up), 0xC1 = right click
        code = "0xC0" if button == "left" else "0xC1"
        args = ["click", code]
        if double:
            args = ["click", "--repeat", "2", "--next-delay", "45", code]
        return self._run_ydotool(args)

    def scroll(self, delta_y: int) -> bool:
        if delta_y == 0:
            return True
        return self._run_ydotool(["mousemove", "-w", "--", "0", str(int(delta_y))])

    def switch_workspace(self, delta: int) -> bool:
        if delta == 0:
            return True
        arg = f"e+{delta}" if delta > 0 else f"e{delta}"
        if self._is_lua_ipc():
            return self._eval_dispatch(f'hl.dsp.focus({{ workspace = "{arg}" }})')
        return self._dispatch("workspace", arg)
