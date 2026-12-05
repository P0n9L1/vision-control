"""Dynamic mapping between static gaze grid zones and live OS desktop windows."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vision.os_backend.base import WindowInfo
from vision.snapping import SnapResult
from vision.zones import ZoneGrid

OWN_WINDOW_PREFIXES: tuple[str, ...] = (
    "Vision OS Control",
    "Vision Control Center",
    "Vision Calibration",
    "Vision Gaze Sandbox",
    "Vision Mini",
)


def filter_external_windows(windows: list[WindowInfo]) -> list[WindowInfo]:
    """Exclude Vision's own UI windows so the HUD never steals gaze lock or closes itself."""
    return [w for w in windows if not w.title.startswith(OWN_WINDOW_PREFIXES)]


def sort_windows_active_first(windows: list[WindowInfo]) -> list[WindowInfo]:
    """Order windows top-to-bottom so focused windows sit visually above unfocused ones."""
    return sorted(windows, key=lambda w: (not w.focused, not w.floating, w.focus_history_id))


@dataclass(frozen=True)
class WindowGridLayout:
    """Cached Z-order-aware area mapping from screen grid cells to open windows."""

    cols: int
    rows: int
    monitor_x: int
    monitor_y: int
    monitor_w: int
    monitor_h: int
    window_addresses: tuple[str, ...]
    weights: np.ndarray
    desktop_weights: np.ndarray
    cell_owner: tuple[str | None, ...]
    window_cells: dict[str, tuple[int, ...]]


@dataclass(frozen=True)
class WindowZoneUpdate:
    """Window selection state computed by aggregating zone probabilities across window cells."""

    window: WindowInfo | None
    window_scores: dict[str, float]
    desktop_prob: float
    confidence: float
    dwell_ms: float
    is_switching: bool
    pending_address: str | None
    switch_progress: float
    raw_x: float
    raw_y: float
    snapped_x: float
    snapped_y: float
    zone_probs: np.ndarray
    layout: WindowGridLayout

    def to_snap_result(self) -> SnapResult:
        dist = 0.0 if self.window is None else self.window.distance_to_point(self.raw_x, self.raw_y)
        return SnapResult(
            raw_x=self.raw_x,
            raw_y=self.raw_y,
            snapped_x=self.snapped_x,
            snapped_y=self.snapped_y,
            window=self.window,
            distance_px=dist,
            dwell_ms=self.dwell_ms,
        )


class WindowZoneBinder:
    """Aggregates gaze zone probabilities dynamically onto desktop window footprints."""

    def __init__(
        self,
        grid: ZoneGrid,
        monitor_x: int = 0,
        monitor_y: int = 0,
        switch_dwell_ms: float = 130.0,
        saccade_dwell_ms: float = 85.0,
        switch_margin: float = 0.08,
        area_exponent: float = 0.40,
        desktop_threshold: float = 0.55,
        subgrid_n: int = 4,
        active_on_top: bool = True,
    ) -> None:
        self.grid = grid
        self.monitor_x = int(monitor_x)
        self.monitor_y = int(monitor_y)
        self.switch_dwell_ms = max(10.0, float(switch_dwell_ms))
        self.saccade_dwell_ms = max(10.0, float(saccade_dwell_ms))
        self.switch_margin = max(0.0, float(switch_margin))
        self.area_exponent = max(0.0, float(area_exponent))
        self.desktop_threshold = min(max(float(desktop_threshold), 0.1), 0.99)
        self.subgrid_n = max(1, int(subgrid_n))
        self.active_on_top = bool(active_on_top)

        self._locked_addr: str | None = None
        self._locked_since: float = 0.0
        self._pending_addr: str | None = None
        self._pending_since: float = 0.0
        self._cache_key: tuple | None = None
        self._cached_layout: WindowGridLayout | None = None

    def reset(self) -> None:
        self._locked_addr = None
        self._locked_since = 0.0
        self._pending_addr = None
        self._pending_since = 0.0
        self._cache_key = None
        self._cached_layout = None

    def build_layout(self, windows: list[WindowInfo]) -> WindowGridLayout:
        """Compute (or return cached) Z-order-aware cell->window fractional coverage."""
        ordered = sort_windows_active_first(windows) if self.active_on_top else list(windows)
        key = (
            self.monitor_x,
            self.monitor_y,
            self.grid.cols,
            self.grid.rows,
            self.grid.width,
            self.grid.height,
            tuple((w.address, w.x, w.y, w.width, w.height, w.floating, w.focused) for w in ordered),
        )
        if self._cached_layout is not None and self._cache_key == key:
            return self._cached_layout

        cols, rows = self.grid.cols, self.grid.rows
        mw, mh = float(self.grid.width), float(self.grid.height)
        n_cells = cols * rows
        n_wins = len(ordered)
        weights = np.zeros((n_cells, n_wins), dtype=np.float64)
        desktop_weights = np.zeros((n_cells,), dtype=np.float64)

        sub_n = self.subgrid_n
        inv_samples = 1.0 / float(sub_n * sub_n)
        sub_offsets = [(k + 0.5) / float(sub_n) for k in range(sub_n)]

        if n_wins == 0:
            desktop_weights.fill(1.0)
        else:
            for r in range(rows):
                for c in range(cols):
                    cell_id = r * cols + c
                    for oy in sub_offsets:
                        py = self.monitor_y + ((r + oy) / float(rows)) * mh
                        for ox in sub_offsets:
                            px = self.monitor_x + ((c + ox) / float(cols)) * mw
                            hit = False
                            for k, win in enumerate(ordered):
                                if win.contains(px, py):
                                    weights[cell_id, k] += inv_samples
                                    hit = True
                                    break
                            if not hit:
                                desktop_weights[cell_id] += inv_samples

            # Guarantee non-zero weight for small unoccluded windows (< 1 cell)
            cell_area = max(1.0, (mw / float(cols)) * (mh / float(rows)))
            for k, win in enumerate(ordered):
                if float(weights[:, k].sum()) > 0.0:
                    continue
                cx, cy = win.center
                if not (self.monitor_x <= cx < self.monitor_x + mw and self.monitor_y <= cy < self.monitor_y + mh):
                    continue
                if any(prev.contains(cx, cy) for prev in ordered[:k]):
                    continue
                col = min(cols - 1, max(0, int(((cx - self.monitor_x) / mw) * cols)))
                row = min(rows - 1, max(0, int(((cy - self.monitor_y) / mh) * rows)))
                cell_id = row * cols + col
                boost = min(0.35, max(0.25, float(win.area) / cell_area))
                weights[cell_id, :] *= 1.0 - boost
                desktop_weights[cell_id] *= 1.0 - boost
                weights[cell_id, k] = boost

        cell_owner_list: list[str | None] = []
        for i in range(n_cells):
            if n_wins == 0:
                cell_owner_list.append(None)
                continue
            best_k = int(np.argmax(weights[i]))
            cell_owner_list.append(ordered[best_k].address if float(weights[i, best_k]) >= 0.25 else None)

        window_cells: dict[str, tuple[int, ...]] = {}
        for k, win in enumerate(ordered):
            ids = tuple(int(i) for i in range(n_cells) if float(weights[i, k]) > 0.0)
            window_cells[win.address] = ids

        layout = WindowGridLayout(
            cols=cols,
            rows=rows,
            monitor_x=self.monitor_x,
            monitor_y=self.monitor_y,
            monitor_w=int(mw),
            monitor_h=int(mh),
            window_addresses=tuple(w.address for w in ordered),
            weights=weights,
            desktop_weights=desktop_weights,
            cell_owner=tuple(cell_owner_list),
            window_cells=window_cells,
        )
        self._cache_key = key
        self._cached_layout = layout
        return layout

    def update(
        self,
        zone_probs: np.ndarray,
        raw_x: float,
        raw_y: float,
        windows: list[WindowInfo],
        timestamp: float,
    ) -> WindowZoneUpdate:
        """Aggregate cell probabilities onto visible windows with dwell hysteresis."""
        ordered = sort_windows_active_first(windows) if self.active_on_top else list(windows)
        layout = self.build_layout(ordered)
        n_cells = layout.cols * layout.rows
        p = np.asarray(zone_probs, dtype=np.float64).ravel()
        if len(p) != n_cells or not np.all(np.isfinite(p)) or float(np.sum(p)) <= 1e-12:
            p = np.full((n_cells,), 1.0 / float(max(1, n_cells)), dtype=np.float64)
        else:
            p = p / float(np.sum(p))

        desktop_prob = float(np.dot(p, layout.desktop_weights))
        win_by_addr = {w.address: w for w in ordered}

        if ordered:
            raw_mass = p @ layout.weights
            cov = np.maximum(0.5, layout.weights.sum(axis=0))
            top_hit_idx: int | None = None
            for k, win in enumerate(ordered):
                if win.contains(raw_x, raw_y):
                    top_hit_idx = k
                    break
            focus_mult = np.ones((len(ordered),), dtype=np.float64)
            for k, win in enumerate(ordered):
                w_cov = float(cov[k])
                if k == top_hit_idx:
                    if win.floating and w_cov <= 1.5:
                        focus_mult[k] = 2.5
                    elif win.floating:
                        focus_mult[k] = 1.6
                    else:
                        focus_mult[k] = 1.25
                elif win.floating and w_cov <= 1.5 and win.distance_to_point(raw_x, raw_y) <= 48.0:
                    focus_mult[k] = 1.6
            raw_scores = (raw_mass * focus_mult) / np.power(cov, self.area_exponent)
            total = float(np.sum(raw_scores))
            if total > 1e-12:
                norm_scores = raw_scores / total
            else:
                norm_scores = np.zeros((len(ordered),), dtype=np.float64)
            window_scores = {w.address: float(norm_scores[k]) for k, w in enumerate(ordered)}
            if desktop_prob >= self.desktop_threshold or total <= 1e-12:
                cand_addr: str | None = None
            else:
                cand_addr = ordered[int(np.argmax(norm_scores))].address
        else:
            window_scores = {}
            cand_addr = None

        if self._locked_addr is not None and self._locked_addr not in win_by_addr:
            self._locked_addr = None
            self._pending_addr = None
            self._pending_since = 0.0

        is_switching = False
        switch_progress = 0.0

        if cand_addr == self._locked_addr:
            self._pending_addr = None
            self._pending_since = 0.0
        elif self._locked_addr is None:
            self._locked_addr = cand_addr
            self._locked_since = timestamp
            self._pending_addr = None
            self._pending_since = 0.0
        else:
            locked_score = window_scores.get(self._locked_addr, 0.0)
            if cand_addr is None:
                allow_switch = desktop_prob >= max(self.desktop_threshold, 0.65)
            else:
                allow_switch = window_scores.get(cand_addr, 0.0) >= locked_score + self.switch_margin

            if allow_switch:
                req_ms = self.saccade_dwell_ms if locked_score < 0.20 else self.switch_dwell_ms
                if cand_addr != self._pending_addr:
                    self._pending_addr = cand_addr
                    self._pending_since = timestamp
                    is_switching = True
                    switch_progress = 0.0
                else:
                    elapsed_ms = max(0.0, (timestamp - self._pending_since) * 1000.0)
                    if elapsed_ms >= req_ms:
                        self._locked_addr = cand_addr
                        self._locked_since = timestamp
                        self._pending_addr = None
                        self._pending_since = 0.0
                        is_switching = False
                        switch_progress = 0.0
                    else:
                        is_switching = True
                        switch_progress = min(1.0, elapsed_ms / req_ms)
            else:
                self._pending_addr = None
                self._pending_since = 0.0

        locked_win = win_by_addr.get(self._locked_addr) if self._locked_addr else None
        if locked_win is None:
            snapped_x = float(raw_x)
            snapped_y = float(raw_y)
            dwell_ms = 0.0
            confidence = desktop_prob
        else:
            pad_x = min(8.0, max(0.0, locked_win.width * 0.25))
            pad_y = min(8.0, max(0.0, locked_win.height * 0.25))
            snapped_x = min(max(float(raw_x), float(locked_win.x + pad_x)), float(locked_win.right - pad_x))
            snapped_y = min(max(float(raw_y), float(locked_win.y + pad_y)), float(locked_win.bottom - pad_y))
            dwell_ms = max(0.0, (timestamp - self._locked_since) * 1000.0)
            confidence = window_scores.get(locked_win.address, 0.0)

        return WindowZoneUpdate(
            window=locked_win,
            window_scores=window_scores,
            desktop_prob=desktop_prob,
            confidence=confidence,
            dwell_ms=dwell_ms,
            is_switching=is_switching,
            pending_address=self._pending_addr,
            switch_progress=switch_progress,
            raw_x=float(raw_x),
            raw_y=float(raw_y),
            snapped_x=snapped_x,
            snapped_y=snapped_y,
            zone_probs=p.copy(),
            layout=layout,
        )


def build_demo_window_layouts(
    width: int,
    height: int,
    monitor_x: int = 0,
    monitor_y: int = 0,
) -> list[tuple[str, list[WindowInfo]]]:
    """Return realistic Hyprland-style window layouts for interactive sandbox testing."""
    w = max(320, int(width))
    h = max(240, int(height))
    gap = 12
    top_pad = 54
    bot_pad = 44
    avail_h = max(120, h - top_pad - bot_pad)
    x0 = int(monitor_x) + gap
    y0 = int(monitor_y) + top_pad
    usable_w = max(200, w - 2 * gap)

    half_w = (usable_w - gap) // 2
    right_x = x0 + half_w + gap
    right_w = usable_w - half_w - gap

    half_h = (avail_h - gap) // 2
    bot_y = y0 + half_h + gap
    bot_h = avail_h - half_h - gap

    layout_2split = [
        WindowInfo("demo_ed", "VS Code", "code", x0, y0, half_w, avail_h, 1, focused=True, focus_history_id=0),
        WindowInfo("demo_term", "Alacritty", "Alacritty", right_x, y0, right_w, avail_h, 1, focused=False, focus_history_id=1),
    ]

    layout_3tiled = [
        WindowInfo("demo_br", "Zen Browser", "zen", x0, y0, half_w, avail_h, 1, focused=True, focus_history_id=0),
        WindowInfo("demo_ed", "VS Code", "code", right_x, y0, right_w, half_h, 1, focused=False, focus_history_id=1),
        WindowInfo("demo_chat", "Telegram", "telegram", right_x, bot_y, right_w, bot_h, 1, focused=False, focus_history_id=2),
    ]

    fl_w = max(220, int(w * 0.24))
    fl_h = max(160, int(h * 0.24))
    fl_x = int(monitor_x + (w - fl_w) * 0.5)
    fl_y = int(monitor_y + (h - fl_h) * 0.5)
    layout_4float = [
        WindowInfo("demo_flt", "QuickNote (Floating)", "floating", fl_x, fl_y, fl_w, fl_h, 1, focused=True, floating=True, focus_history_id=0),
        WindowInfo("demo_tl", "Zen Browser", "zen", x0, y0, half_w, half_h, 1, focused=False, focus_history_id=1),
        WindowInfo("demo_tr", "VS Code", "code", right_x, y0, right_w, half_h, 1, focused=False, focus_history_id=2),
        WindowInfo("demo_bl", "Files", "thunar", x0, bot_y, half_w, bot_h, 1, focused=False, focus_history_id=3),
        WindowInfo("demo_br", "Terminal", "kitty", right_x, bot_y, right_w, bot_h, 1, focused=False, focus_history_id=4),
    ]

    return [
        ("2-Split", layout_2split),
        ("3-Tiled", layout_3tiled),
        ("4-Tiled + Floating", layout_4float),
    ]
