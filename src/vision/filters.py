"""Low-latency signal smoothing filters (One-Euro Filter + Spike Despiker)."""

from __future__ import annotations

from collections import deque
import math
from statistics import median


def _smoothing_factor(dt: float, cutoff: float) -> float:
    r = 2.0 * math.pi * cutoff * dt
    return r / (r + 1.0)


def _exponential_smoothing(alpha: float, x: float, x_prev: float) -> float:
    return alpha * x + (1.0 - alpha) * x_prev


class OneEuroFilter:
    """Adaptive low-pass filter (Casiez et al., CHI 2012).

    Smooths jitter strongly during fixations while staying snappy during saccades.
    """

    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.03,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: float | None = None
        self._dx_prev: float = 0.0
        self._t_prev: float | None = None

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    def __call__(self, x: float, timestamp: float) -> float:
        if self._t_prev is None or self._x_prev is None:
            self._x_prev = float(x)
            self._dx_prev = 0.0
            self._t_prev = float(timestamp)
            return self._x_prev

        dt = timestamp - self._t_prev
        if dt <= 1e-6:
            return self._x_prev

        dx = (x - self._x_prev) / dt
        alpha_d = _smoothing_factor(dt, self.d_cutoff)
        dx_hat = _exponential_smoothing(alpha_d, dx, self._dx_prev)

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        alpha = _smoothing_factor(dt, cutoff)
        x_hat = _exponential_smoothing(alpha, x, self._x_prev)

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = float(timestamp)
        return x_hat


class OneEuroFilter2D:
    """2D screen-space One-Euro Filter."""

    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.03,
        d_cutoff: float = 1.0,
    ) -> None:
        self._fx = OneEuroFilter(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
        self._fy = OneEuroFilter(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)

    def reset(self) -> None:
        self._fx.reset()
        self._fy.reset()

    def __call__(self, x: float, y: float, timestamp: float) -> tuple[float, float]:
        return self._fx(x, timestamp), self._fy(y, timestamp)


class ScreenGazeFilter:
    """Normalized [0, 1] 3-frame median despiker + One-Euro filter for screen gaze.

    Operating in normalized [0, 1] screen coordinates prevents pixel-scale velocity
    from blowing up One-Euro's adaptive cutoff, while the rolling median removes
    single-frame landmark spikes without adding latency to sustained saccades.
    """

    def __init__(
        self,
        screen_width: int,
        screen_height: int,
        min_cutoff: float = 0.55,
        beta: float = 1.8,
        d_cutoff: float = 1.0,
        median_window: int = 3,
        deadzone_px: float = 26.0,
    ) -> None:
        self.screen_width = max(1, int(screen_width))
        self.screen_height = max(1, int(screen_height))
        self.deadzone_px = max(0.0, float(deadzone_px))
        self._buf_x: deque[float] = deque(maxlen=max(1, int(median_window)))
        self._buf_y: deque[float] = deque(maxlen=max(1, int(median_window)))
        self._euro = OneEuroFilter2D(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
        self._anchor_x: float | None = None
        self._anchor_y: float | None = None

    def reset(self) -> None:
        self._buf_x.clear()
        self._buf_y.clear()
        self._euro.reset()
        self._anchor_x = None
        self._anchor_y = None

    def __call__(self, raw_x: float, raw_y: float, timestamp: float) -> tuple[float, float]:
        nx = min(max(float(raw_x) / self.screen_width, 0.0), 1.0)
        ny = min(max(float(raw_y) / self.screen_height, 0.0), 1.0)
        self._buf_x.append(nx)
        self._buf_y.append(ny)

        mx = float(median(self._buf_x))
        my = float(median(self._buf_y))
        fx, fy = self._euro(mx, my, timestamp)

        px = min(max(fx * self.screen_width, 0.0), float(self.screen_width - 1))
        py = min(max(fy * self.screen_height, 0.0), float(self.screen_height - 1))

        if self._anchor_x is None or self._anchor_y is None or self.deadzone_px <= 0.0:
            self._anchor_x = px
            self._anchor_y = py
            return px, py

        dist = math.hypot(px - self._anchor_x, py - self._anchor_y)
        if dist < self.deadzone_px:
            alpha = 0.08 * (dist / self.deadzone_px)
            self._anchor_x = self._anchor_x + alpha * (px - self._anchor_x)
            self._anchor_y = self._anchor_y + alpha * (py - self._anchor_y)
        else:
            self._anchor_x = px
            self._anchor_y = py

        return self._anchor_x, self._anchor_y
