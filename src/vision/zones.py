"""Discrete screen zone grid, probabilistic saccade-aware classifier, and fast session calibrator."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
import math
from pathlib import Path
from statistics import median

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler

from vision.os_backend.base import WindowInfo
from vision.perception.calibration import _clean_point_outliers


GRID_PRESETS: tuple[tuple[int, int], ...] = (
    (6, 4),   # 24 zones (default)
    (4, 3),   # 12 zones
    (3, 3),   # 9 zones
    (3, 2),   # 6 zones
    (10, 5),  # 50 zones (fine grid)
)

_COUNT_SHORTCUTS: dict[str, tuple[int, int]] = {
    "50": (10, 5),
    "24": (6, 4),
    "12": (4, 3),
    "9": (3, 3),
    "6": (3, 2),
    "4": (2, 2),
}

_LABELS_4X3: tuple[str, ...] = (
    "Browser", "Terminal", "Editor", "Music",
    "Notes", "Files", "Chat", "Video",
    "Mail", "Docs", "Calendar", "Settings",
)


def parse_grid_spec(spec: str) -> tuple[int, int]:
    """Parse grid spec like '10x5', '10×5', or zone count shortcut ('50', '24', '12', '9', '6', '4')."""
    cleaned = spec.strip().lower().replace("×", "x")
    if not cleaned:
        raise ValueError("Grid spec cannot be empty.")
    if cleaned in _COUNT_SHORTCUTS:
        return _COUNT_SHORTCUTS[cleaned]
    if "x" not in cleaned:
        raise ValueError(
            f"Unsupported grid spec '{spec}'. Use '<cols>x<rows>' (e.g. '10x5') or a count (50, 24, 12, 9, 6, 4)."
        )
    parts = cleaned.split("x")
    if len(parts) != 2:
        raise ValueError(f"Invalid grid spec '{spec}'. Expected '<cols>x<rows>'.")
    try:
        cols = int(parts[0].strip())
        rows = int(parts[1].strip())
    except ValueError as exc:
        raise ValueError(f"Invalid grid dimensions in '{spec}'.") from exc
    if cols < 1 or rows < 1:
        raise ValueError(f"Grid dimensions must be positive integers, got {cols}x{rows}.")
    return cols, rows


def next_grid_preset(cols: int, rows: int) -> tuple[int, int]:
    """Cycle through GRID_PRESETS (50 -> 24 -> 12 -> 9 -> 6 zones)."""
    cur = (int(cols), int(rows))
    if cur in GRID_PRESETS:
        return GRID_PRESETS[(GRID_PRESETS.index(cur) + 1) % len(GRID_PRESETS)]
    return GRID_PRESETS[0]


@dataclass(frozen=True)
class ScreenZone:
    """Single static screen zone with pixel geometry and normalized center."""

    zone_id: int
    col: int
    row: int
    x: int
    y: int
    width: int
    height: int
    cx: float
    cy: float
    norm_cx: float
    norm_cy: float
    label: str

    @property
    def right(self) -> int:
        return self.x + self.width

    @property
    def bottom(self) -> int:
        return self.y + self.height

    def to_window_info(self) -> WindowInfo:
        return WindowInfo(
            address=f"zone_{self.zone_id}",
            title=self.label,
            app_class=f"zone_{self.zone_id}",
            x=self.x,
            y=self.y,
            width=self.width,
            height=self.height,
            workspace_id=1,
        )


class ZoneGrid:
    """Partitions screen (or padded canvas) into static rectangular zones."""

    def __init__(
        self,
        width: int,
        height: int,
        cols: int = 6,
        rows: int = 4,
        pad_x: int = 0,
        pad_y: int = 0,
        gap: int = 0,
    ) -> None:
        if cols < 1 or rows < 1:
            raise ValueError(f"cols and rows must be >= 1, got {cols}x{rows}.")
        self.width = max(1, int(width))
        self.height = max(1, int(height))
        self._cols = int(cols)
        self._rows = int(rows)
        self.pad_x = max(0, int(pad_x))
        self.pad_y = max(0, int(pad_y))
        self.gap = max(0, int(gap))

        usable_w = max(self._cols, self.width - 2 * self.pad_x - max(0, self._cols - 1) * self.gap)
        usable_h = max(self._rows, self.height - 2 * self.pad_y - max(0, self._rows - 1) * self.gap)
        cell_w = usable_w / float(self._cols)
        cell_h = usable_h / float(self._rows)

        use_app_labels = (self._cols, self._rows) == (4, 3)
        zones: list[ScreenZone] = []
        centers: list[tuple[float, float]] = []

        idx = 0
        for r in range(self._rows):
            y1 = self.pad_y + int(round(r * cell_h)) + r * self.gap
            y2 = self.pad_y + int(round((r + 1) * cell_h)) + r * self.gap
            zh = max(1, y2 - y1)
            for c in range(self._cols):
                x1 = self.pad_x + int(round(c * cell_w)) + c * self.gap
                x2 = self.pad_x + int(round((c + 1) * cell_w)) + c * self.gap
                zw = max(1, x2 - x1)
                cx = x1 + zw * 0.5
                cy = y1 + zh * 0.5
                # Uniform screen-space centers avoid HUD padding shifting top/bottom probabilities
                ncx = (c + 0.5) / float(self._cols)
                ncy = (r + 0.5) / float(self._rows)
                label = _LABELS_4X3[idx] if use_app_labels else str(idx + 1)
                zones.append(
                    ScreenZone(
                        zone_id=idx,
                        col=c,
                        row=r,
                        x=x1,
                        y=y1,
                        width=zw,
                        height=zh,
                        cx=cx,
                        cy=cy,
                        norm_cx=ncx,
                        norm_cy=ncy,
                        label=label,
                    )
                )
                centers.append((ncx, ncy))
                idx += 1

        self._zones = zones
        self._centers_norm = np.asarray(centers, dtype=np.float64)

    @property
    def cols(self) -> int:
        return self._cols

    @property
    def rows(self) -> int:
        return self._rows

    @property
    def count(self) -> int:
        return len(self._zones)

    @property
    def zones(self) -> list[ScreenZone]:
        return self._zones

    @property
    def centers_norm(self) -> np.ndarray:
        return self._centers_norm

    @property
    def spec(self) -> str:
        return f"{self._cols}x{self._rows}"


@dataclass(frozen=True)
class ZoneUpdate:
    """Output of ZoneGazeClassifier at the current frame."""

    zone: ScreenZone
    probabilities: np.ndarray
    confidence: float
    is_switching: bool
    pending_zone_id: int | None
    switch_progress: float
    calibrated_x: float
    calibrated_y: float


class ZoneGazeClassifier:
    """Bayesian Gaussian-likelihood EMA + saccade-aware dwell hysteresis zone classifier."""

    def __init__(
        self,
        grid: ZoneGrid,
        sigma_x_norm: float | None = None,
        sigma_y_norm: float | None = None,
        switch_dwell_ms: float = 150.0,
        saccade_dwell_ms: float = 95.0,
        median_window: int = 3,
    ) -> None:
        self.grid = grid
        min_sx = max(0.065, 0.75 / grid.cols)
        min_sy = max(0.080, 0.75 / grid.rows)
        default_sx = max(min_sx, 0.85 / grid.cols)
        default_sy = max(min_sy, 0.85 / grid.rows)
        self.sigma_x_norm = (
            min(max(float(sigma_x_norm), min_sx), 0.24) if sigma_x_norm is not None else default_sx
        )
        self.sigma_y_norm = (
            min(max(float(sigma_y_norm), min_sy), 0.28) if sigma_y_norm is not None else default_sy
        )
        self.switch_dwell_ms = max(10.0, float(switch_dwell_ms))
        self.saccade_dwell_ms = max(10.0, float(saccade_dwell_ms))
        self.switch_margin = max(0.04, min(0.09, 0.35 / math.sqrt(grid.count)))

        # Precompute uniform-screen prior so corners/edges do not outweigh interior cells
        ux = np.linspace(0.0, 1.0, 48)
        uy = np.linspace(0.0, 1.0, 32)
        gx, gy = np.meshgrid(ux, uy)
        pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
        c = self.grid.centers_norm
        d2_unif = ((pts[:, None, 0] - c[None, :, 0]) / self.sigma_x_norm) ** 2 + (
            (pts[:, None, 1] - c[None, :, 1]) / self.sigma_y_norm
        ) ** 2
        lg_unif = -0.5 * d2_unif
        lg_unif -= np.max(lg_unif, axis=1, keepdims=True)
        p_unif = np.exp(lg_unif)
        p_unif /= np.sum(p_unif, axis=1, keepdims=True)
        self._prior = np.maximum(np.mean(p_unif, axis=0), 1e-6)

        win = max(1, int(median_window))
        self._buf_x: deque[float] = deque(maxlen=win)
        self._buf_y: deque[float] = deque(maxlen=win)
        self._probs: np.ndarray | None = None
        self._locked_id: int | None = None
        self._pending_id: int | None = None
        self._pending_since: float = 0.0

    def reset(self) -> None:
        self._buf_x.clear()
        self._buf_y.clear()
        self._probs = None
        self._locked_id = None
        self._pending_id = None
        self._pending_since = 0.0

    def update(self, raw_x: float, raw_y: float, timestamp: float) -> ZoneUpdate:
        nx = min(max(float(raw_x) / self.grid.width, 0.0), 1.0)
        ny = min(max(float(raw_y) / self.grid.height, 0.0), 1.0)
        self._buf_x.append(nx)
        self._buf_y.append(ny)

        mx = float(median(self._buf_x))
        my = float(median(self._buf_y))
        cal_x = mx * self.grid.width
        cal_y = my * self.grid.height

        centers = self.grid.centers_norm
        d2 = ((mx - centers[:, 0]) / self.sigma_x_norm) ** 2 + (
            (my - centers[:, 1]) / self.sigma_y_norm
        ) ** 2
        logits = -0.5 * d2
        logits -= np.max(logits)
        p_t = np.exp(logits)
        p_t /= np.sum(p_t)
        p_t /= self._prior
        p_t /= np.sum(p_t)

        if self._probs is None or self._locked_id is None:
            self._probs = p_t.copy()
            self._locked_id = int(np.argmax(p_t))
            zone = self.grid.zones[self._locked_id]
            return ZoneUpdate(
                zone=zone,
                probabilities=self._probs.copy(),
                confidence=float(self._probs[self._locked_id]),
                is_switching=False,
                pending_zone_id=None,
                switch_progress=0.0,
                calibrated_x=cal_x,
                calibrated_y=cal_y,
            )

        locked_zone = self.grid.zones[self._locked_id]
        d_cells = math.hypot(
            (mx - locked_zone.norm_cx) * self.grid.cols,
            (my - locked_zone.norm_cy) * self.grid.rows,
        )
        if d_cells <= 1.2:
            alpha = 0.14
        elif d_cells >= 2.0:
            alpha = 0.55
        else:
            frac = (d_cells - 1.2) / 0.8
            alpha = 0.14 + frac * (0.55 - 0.14)

        self._probs = alpha * p_t + (1.0 - alpha) * self._probs
        prob_sum = float(np.sum(self._probs))
        if prob_sum > 1e-12:
            self._probs /= prob_sum

        cand = int(np.argmax(self._probs))
        is_switching = False
        switch_progress = 0.0

        if cand != self._locked_id and (
            float(self._probs[cand]) >= float(self._probs[self._locked_id]) + self.switch_margin
        ):
            req_ms = self.saccade_dwell_ms if d_cells > 2.0 else self.switch_dwell_ms
            if cand != self._pending_id:
                self._pending_id = cand
                self._pending_since = timestamp
                is_switching = True
                switch_progress = 0.0
            else:
                elapsed_ms = max(0.0, (timestamp - self._pending_since) * 1000.0)
                if elapsed_ms >= req_ms:
                    self._locked_id = cand
                    self._pending_id = None
                    self._pending_since = 0.0
                    is_switching = False
                    switch_progress = 0.0
                else:
                    is_switching = True
                    switch_progress = min(1.0, elapsed_ms / req_ms)
        else:
            self._pending_id = None
            self._pending_since = 0.0

        final_zone = self.grid.zones[self._locked_id]
        return ZoneUpdate(
            zone=final_zone,
            probabilities=self._probs.copy(),
            confidence=float(self._probs[self._locked_id]),
            is_switching=is_switching,
            pending_zone_id=self._pending_id,
            switch_progress=switch_progress,
            calibrated_x=cal_x,
            calibrated_y=cal_y,
        )


def generate_session_anchor_grid(
    width: int,
    height: int,
    margin_ratio: float | None = None,
    margin_x: float = 0.08,
    margin_y: float = 0.11,
) -> list[tuple[int, int]]:
    """Generate 3x3 session calibration anchors aligned to outer zone centers (8% / 11%)."""
    if margin_ratio is not None:
        mx = min(max(float(margin_ratio), 0.02), 0.25)
        my = mx
    else:
        mx = min(max(float(margin_x), 0.02), 0.25)
        my = min(max(float(margin_y), 0.02), 0.25)

    x_ratios = (mx, 0.5, 1.0 - mx)
    y_ratios = (my, 0.5, 1.0 - my)
    points: list[tuple[int, int]] = []
    for yr in y_ratios:
        for xr in x_ratios:
            px = int(round(xr * max(1, width - 1)))
            py = int(round(yr * max(1, height - 1)))
            points.append((px, py))
    return points


@dataclass(frozen=True)
class SessionCalibrationMetrics:
    """Validation metrics from 12-second 9-point personal session calibration."""

    num_samples: int
    mean_error_px: float
    mean_error_x_px: float
    mean_error_y_px: float
    sigma_x_norm: float
    sigma_y_norm: float
    alpha_x: float
    alpha_y: float
    span_x: tuple[float, float]
    span_y: tuple[float, float]
    gain_x: float = 1.0
    gain_y: float = 1.0
    offset_x: float = 0.0
    offset_y: float = 0.0


class PersonalSessionCalibrator:
    """Fast 2D affine session warp on top of PersonalGazeNet fixing shift & edge compression."""

    def __init__(
        self,
        screen_width: int = 1920,
        screen_height: int = 1080,
    ) -> None:
        self.screen_width = max(1, int(screen_width))
        self.screen_height = max(1, int(screen_height))
        self.version = 1

        self._mean: np.ndarray | None = None
        self._scale: np.ndarray | None = None
        self._coef_x: np.ndarray | None = None
        self._intercept_x: float = 0.0
        self._coef_y: np.ndarray | None = None
        self._intercept_y: float = 0.0
        self.sigma_x_norm: float = 0.065
        self.sigma_y_norm: float = 0.080

    @property
    def is_fitted(self) -> bool:
        return (
            self._mean is not None
            and self._scale is not None
            and self._coef_x is not None
            and self._coef_y is not None
        )

    def fit(
        self,
        raw_norm_xy: np.ndarray,
        target_norm_xy: np.ndarray,
        point_ids: np.ndarray | None = None,
    ) -> SessionCalibrationMetrics:
        x = np.asarray(raw_norm_xy, dtype=np.float64)
        y = np.asarray(target_norm_xy, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != 2 or y.ndim != 2 or y.shape[1] != 2 or len(x) < 6:
            raise ValueError("Need at least 6 samples of shape (N, 2) for session calibration.")

        if point_ids is not None:
            pids = np.asarray(point_ids, dtype=np.int32)
            x, y, pids = _clean_point_outliers(x, y, pids)
        else:
            pids = None

        alphas = np.logspace(-3, 2, 18)
        ax = self._select_alpha_lopo(x, y[:, 0], pids, alphas)
        ay = self._select_alpha_lopo(x, y[:, 1], pids, alphas)

        scaler = StandardScaler()
        x_std = scaler.fit_transform(x)
        scale_safe = np.where(scaler.scale_ < 1e-6, 1.0, scaler.scale_)

        reg_x = Ridge(alpha=ax).fit(x_std, y[:, 0])
        reg_y = Ridge(alpha=ay).fit(x_std, y[:, 1])

        # Extract physical affine matrix around screen center (0.5, 0.5) & clamp extreme gains
        a_xx = float(np.clip(reg_x.coef_[0] / scale_safe[0], 0.85, 1.25))
        a_xy = float(np.clip(reg_x.coef_[1] / scale_safe[1], -0.12, 0.12))
        a_yx = float(np.clip(reg_y.coef_[0] / scale_safe[0], -0.12, 0.12))
        a_yy = float(np.clip(reg_y.coef_[1] / scale_safe[1], 0.85, 1.28))

        raw_a_xx = float(reg_x.coef_[0] / scale_safe[0])
        raw_a_xy = float(reg_x.coef_[1] / scale_safe[1])
        raw_a_yx = float(reg_y.coef_[0] / scale_safe[0])
        raw_a_yy = float(reg_y.coef_[1] / scale_safe[1])
        b_x = float(
            np.clip(
                reg_x.intercept_ + raw_a_xx * (0.5 - scaler.mean_[0]) + raw_a_xy * (0.5 - scaler.mean_[1]) - 0.5,
                -0.15,
                0.15,
            )
        )
        b_y = float(
            np.clip(
                reg_y.intercept_ + raw_a_yx * (0.5 - scaler.mean_[0]) + raw_a_yy * (0.5 - scaler.mean_[1]) - 0.5,
                -0.15,
                0.15,
            )
        )

        self._mean = np.array([0.5, 0.5], dtype=np.float64)
        self._scale = np.array([1.0, 1.0], dtype=np.float64)
        self._coef_x = np.array([a_xx, a_xy], dtype=np.float64)
        self._intercept_x = 0.5 + b_x
        self._coef_y = np.array([a_yx, a_yy], dtype=np.float64)
        self._intercept_y = 0.5 + b_y

        # Evaluate honest LOPO error when point groups exist
        oof = self._lopo_predict(x, y, pids, ax, ay)
        err_x = np.abs(oof[:, 0] - y[:, 0]) * self.screen_width
        err_y = np.abs(oof[:, 1] - y[:, 1]) * self.screen_height
        mean_err = float(np.hypot(err_x, err_y).mean())

        # Empirical per-point noise std from bounded calibrated predictions
        xc = x - self._mean
        pred_x = np.clip((xc @ self._coef_x) + self._intercept_x, 0.0, 1.0)
        pred_y = np.clip((xc @ self._coef_y) + self._intercept_y, 0.0, 1.0)
        in_pred = np.column_stack([pred_x, pred_y])
        std_xs: list[float] = []
        std_ys: list[float] = []
        if pids is not None:
            for pid in np.unique(pids):
                m = pids == pid
                if int(np.sum(m)) >= 2:
                    std_xs.append(float(np.std(in_pred[m, 0])))
                    std_ys.append(float(np.std(in_pred[m, 1])))
        if std_xs:
            sx = min(max(float(np.median(std_xs)), 0.04), 0.16)
            sy = min(max(float(np.median(std_ys)), 0.04), 0.16)
        else:
            sx, sy = 0.065, 0.080
        self.sigma_x_norm = sx
        self.sigma_y_norm = sy

        return SessionCalibrationMetrics(
            num_samples=int(len(x)),
            mean_error_px=mean_err,
            mean_error_x_px=float(err_x.mean()),
            mean_error_y_px=float(err_y.mean()),
            sigma_x_norm=sx,
            sigma_y_norm=sy,
            alpha_x=ax,
            alpha_y=ay,
            span_x=(float(in_pred[:, 0].min()), float(in_pred[:, 0].max())),
            span_y=(float(in_pred[:, 1].min()), float(in_pred[:, 1].max())),
            gain_x=a_xx,
            gain_y=a_yy,
            offset_x=b_x,
            offset_y=b_y,
        )

    @staticmethod
    def _select_alpha_lopo(
        x: np.ndarray,
        target: np.ndarray,
        pids: np.ndarray | None,
        alphas: np.ndarray,
    ) -> float:
        if pids is None or len(np.unique(pids)) < 2:
            return 0.5
        logo = LeaveOneGroupOut()
        best_alpha = float(alphas[0])
        best_mse = float("inf")
        for alpha in alphas:
            sq_errs: list[float] = []
            for tr, va in logo.split(x, target, pids):
                sc = StandardScaler()
                x_tr = sc.fit_transform(x[tr])
                sc_safe = np.where(sc.scale_ < 1e-6, 1.0, sc.scale_)
                x_va = (x[va] - sc.mean_) / sc_safe
                reg = Ridge(alpha=float(alpha)).fit(x_tr, target[tr])
                pr = np.clip(reg.predict(x_va), 0.0, 1.0)
                sq_errs.extend(((pr - target[va]) ** 2).tolist())
            mse = float(np.mean(sq_errs))
            if mse < best_mse:
                best_mse = mse
                best_alpha = float(alpha)
        return best_alpha

    @staticmethod
    def _lopo_predict(
        x: np.ndarray,
        y: np.ndarray,
        pids: np.ndarray | None,
        ax: float,
        ay: float,
    ) -> np.ndarray:
        if pids is None or len(np.unique(pids)) < 2:
            sc = StandardScaler()
            xs = sc.fit_transform(x)
            rx = Ridge(alpha=ax).fit(xs, y[:, 0])
            ry = Ridge(alpha=ay).fit(xs, y[:, 1])
            return np.clip(np.column_stack([rx.predict(xs), ry.predict(xs)]), 0.0, 1.0)

        oof = np.zeros_like(y)
        logo = LeaveOneGroupOut()
        for tr, va in logo.split(x, y, pids):
            sc = StandardScaler()
            x_tr = sc.fit_transform(x[tr])
            sc_safe = np.where(sc.scale_ < 1e-6, 1.0, sc.scale_)
            x_va = (x[va] - sc.mean_) / sc_safe
            rx = Ridge(alpha=ax).fit(x_tr, y[tr, 0])
            ry = Ridge(alpha=ay).fit(x_tr, y[tr, 1])
            oof[va, 0] = np.clip(rx.predict(x_va), 0.0, 1.0)
            oof[va, 1] = np.clip(ry.predict(x_va), 0.0, 1.0)
        return oof

    def predict_px(
        self,
        raw_x: float,
        raw_y: float,
        screen_width: int | None = None,
        screen_height: int | None = None,
    ) -> tuple[float, float]:
        if not self.is_fitted:
            raise RuntimeError("PersonalSessionCalibrator has not been fitted yet.")
        w = max(1, int(screen_width or self.screen_width))
        h = max(1, int(screen_height or self.screen_height))

        pt = np.array([float(raw_x) / w, float(raw_y) / h], dtype=np.float64)
        z = (pt - self._mean) / self._scale
        nx = float(np.clip(float(z @ self._coef_x) + self._intercept_x, 0.0, 1.0))
        ny = float(np.clip(float(z @ self._coef_y) + self._intercept_y, 0.0, 1.0))
        return (
            min(max(nx * w, 0.0), float(w - 1)),
            min(max(ny * h, 0.0), float(h - 1)),
        )

    def save(self, path: Path) -> None:
        if not self.is_fitted:
            raise RuntimeError("Cannot save unfitted PersonalSessionCalibrator.")
        payload = {
            "version": self.version,
            "screen_width": self.screen_width,
            "screen_height": self.screen_height,
            "mean": self._mean.tolist(),
            "scale": self._scale.tolist(),
            "coef_x": self._coef_x.tolist(),
            "intercept_x": self._intercept_x,
            "coef_y": self._coef_y.tolist(),
            "intercept_y": self._intercept_y,
            "sigma_x_norm": self.sigma_x_norm,
            "sigma_y_norm": self.sigma_y_norm,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> PersonalSessionCalibrator:
        data = json.loads(path.read_text(encoding="utf-8"))
        obj = cls(
            screen_width=int(data["screen_width"]),
            screen_height=int(data["screen_height"]),
        )
        obj.version = int(data.get("version", 1))
        obj._mean = np.asarray(data["mean"], dtype=np.float64)
        obj._scale = np.asarray(data["scale"], dtype=np.float64)
        obj._coef_x = np.asarray(data["coef_x"], dtype=np.float64)
        obj._intercept_x = float(data["intercept_x"])
        obj._coef_y = np.asarray(data["coef_y"], dtype=np.float64)
        obj._intercept_y = float(data["intercept_y"])
        obj.sigma_x_norm = float(data.get("sigma_x_norm", 0.065))
        obj.sigma_y_norm = float(data.get("sigma_y_norm", 0.080))
        return obj
