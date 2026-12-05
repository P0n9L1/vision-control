"""Window-Aware Magnetic Snapping for gaze points."""

from __future__ import annotations

from dataclasses import dataclass

from vision.os_backend.base import WindowInfo


@dataclass(frozen=True)
class SnapResult:
    """Result of snapping a raw screen-space gaze coordinate to desktop windows."""

    raw_x: float
    raw_y: float
    snapped_x: float
    snapped_y: float
    window: WindowInfo | None
    distance_px: float
    dwell_ms: float


class WindowSnapper:
    """Magnetically snaps noisy gaze coordinates onto open OS windows with hysteresis.

    Because webcam gaze trackers typically have 1.5-3 cm angular noise, snapping onto
    known OS window rectangles eliminates cursor jitter when selecting or managing windows.
    """

    def __init__(
        self,
        snap_margin_px: float = 56.0,
        hysteresis_ms: float = 150.0,
    ) -> None:
        self.snap_margin_px = float(snap_margin_px)
        self.hysteresis_ms = float(hysteresis_ms)

        self._locked_address: str | None = None
        self._locked_since: float = 0.0
        self._pending_address: str | None = None
        self._pending_since: float = 0.0

    def reset(self) -> None:
        self._locked_address = None
        self._locked_since = 0.0
        self._pending_address = None
        self._pending_since = 0.0

    def _pick_candidate(
        self,
        gx: float,
        gy: float,
        windows: list[WindowInfo],
    ) -> tuple[WindowInfo | None, float]:
        if not windows:
            return None, float("inf")

        # 1. Exact hit: floating windows already sorted before tiled windows
        for win in windows:
            if win.contains(gx, gy):
                return win, 0.0

        # 2. Magnetic pull: closest window within snap_margin_px
        best_win: WindowInfo | None = None
        best_dist = self.snap_margin_px
        for win in windows:
            dist = win.distance_to_point(gx, gy)
            if dist <= best_dist:
                best_dist = dist
                best_win = win
        return best_win, best_dist

    def update(
        self,
        gx: float,
        gy: float,
        windows: list[WindowInfo],
        timestamp: float,
    ) -> SnapResult:
        win_by_addr = {w.address: w for w in windows}

        # If previously locked window disappeared, clear lock immediately
        if self._locked_address is not None and self._locked_address not in win_by_addr:
            self._locked_address = None

        candidate, dist = self._pick_candidate(gx, gy, windows)
        cand_addr = candidate.address if candidate is not None else None

        if cand_addr == self._locked_address:
            self._pending_address = None
        elif self._locked_address is None:
            self._locked_address = cand_addr
            self._locked_since = timestamp
            self._pending_address = None
        else:
            if cand_addr != self._pending_address:
                self._pending_address = cand_addr
                self._pending_since = timestamp
            elif (timestamp - self._pending_since) * 1000.0 >= self.hysteresis_ms:
                self._locked_address = cand_addr
                self._locked_since = timestamp
                self._pending_address = None

        locked_win = win_by_addr.get(self._locked_address) if self._locked_address else None
        if locked_win is None:
            return SnapResult(
                raw_x=gx,
                raw_y=gy,
                snapped_x=gx,
                snapped_y=gy,
                window=None,
                distance_px=dist,
                dwell_ms=0.0,
            )

        # Clamp snapped point inside the locked window (softly pulled from raw gaze)
        snapped_x = min(max(gx, float(locked_win.x + 8)), float(locked_win.right - 8))
        snapped_y = min(max(gy, float(locked_win.y + 8)), float(locked_win.bottom - 8))
        dwell_ms = max(0.0, (timestamp - self._locked_since) * 1000.0)
        locked_dist = locked_win.distance_to_point(gx, gy)

        return SnapResult(
            raw_x=gx,
            raw_y=gy,
            snapped_x=snapped_x,
            snapped_y=snapped_y,
            window=locked_win,
            distance_px=locked_dist,
            dwell_ms=dwell_ms,
        )
