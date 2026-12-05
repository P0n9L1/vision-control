"""Personal 13-point screen calibration with axis-decoupled Leave-One-Point-Out Ridge (v3)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler

from vision.perception.gaze_model import AXIS_X_INDICES, AXIS_Y_INDICES


CALIBRATION_VERSION = 3


@dataclass(frozen=True)
class CalibrationMetrics:
    num_samples: int
    mean_error_px: float
    error_pct_width: float
    alpha_x: float
    alpha_y: float
    mean_error_x_px: float = 0.0
    mean_error_y_px: float = 0.0


def _clean_point_outliers(
    x: np.ndarray,
    y: np.ndarray,
    point_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep middle ~70% / <=2.0 MAD samples per calibration point to reject saccade tails."""
    keep_mask = np.zeros(len(x), dtype=bool)
    for pid in np.unique(point_ids):
        idxs = np.where(point_ids == pid)[0]
        if len(idxs) <= 5:
            keep_mask[idxs] = True
            continue
        pts = x[idxs]
        med = np.median(pts, axis=0)
        mad = np.median(np.abs(pts - med), axis=0)
        mad = np.where(mad < 1e-6, 1.0, mad)
        dists = np.linalg.norm((pts - med) / mad, axis=1)
        med_d = float(np.median(dists))
        mad_d = float(np.median(np.abs(dists - med_d))) + 1e-6
        thresh = max(med_d + 2.0 * mad_d, float(np.quantile(dists, 0.70)))
        kept = idxs[dists <= thresh]
        if len(kept) < 3:
            order = np.argsort(dists)
            kept = idxs[order[: max(3, len(idxs) // 2)]]
        keep_mask[kept] = True
    return x[keep_mask], y[keep_mask], point_ids[keep_mask]


def _axis_column_slices(n_features: int) -> tuple[list[int], list[int]]:
    if n_features == 10:
        return list(AXIS_X_INDICES), list(AXIS_Y_INDICES)
    all_cols = list(range(n_features))
    return all_cols, all_cols


class GazeCalibrator:
    """Maps compact axis-decoupled gaze + head features to logical screen pixels (x, y)."""

    def __init__(
        self,
        screen_width: int = 1920,
        screen_height: int = 1080,
        feature_mode: str = "mediapipe_baseline",
        version: int = CALIBRATION_VERSION,
    ) -> None:
        self.screen_width = int(screen_width)
        self.screen_height = int(screen_height)
        self.feature_mode = feature_mode
        self.version = int(version)

        self._mean: np.ndarray | None = None
        self._scale: np.ndarray | None = None
        self._coef_x: np.ndarray | None = None
        self._intercept_x: float = 0.0
        self._coef_y: np.ndarray | None = None
        self._intercept_y: float = 0.0

    @property
    def is_fitted(self) -> bool:
        return self._coef_x is not None and self._coef_y is not None

    @property
    def feature_dim(self) -> int:
        return int(self._coef_x.shape[0]) if self._coef_x is not None else 0

    def fit(
        self,
        features: np.ndarray,
        targets_xy: np.ndarray,
        point_ids: np.ndarray | None = None,
    ) -> CalibrationMetrics:
        x = np.asarray(features, dtype=np.float64)
        y = np.asarray(targets_xy, dtype=np.float64)
        if x.ndim != 2 or y.ndim != 2 or y.shape[1] != 2 or len(x) < 9:
            raise ValueError("Need at least 9 calibration samples with shape (N, F) and (N, 2).")

        if point_ids is not None:
            pids = np.asarray(point_ids, dtype=np.int32)
            x, y, pids = _clean_point_outliers(x, y, pids)
        else:
            pids = None

        n_features = x.shape[1]
        x_cols, y_cols = _axis_column_slices(n_features)
        alphas = np.logspace(-1, 4, 25)
        best_ax, best_ay = self._select_alphas_lopo(x, y, pids, alphas, x_cols, y_cols)

        scaler = StandardScaler()
        x_std = scaler.fit_transform(x)
        reg_x = Ridge(alpha=best_ax).fit(x_std[:, x_cols], y[:, 0])
        reg_y = Ridge(alpha=best_ay).fit(x_std[:, y_cols], y[:, 1])

        coef_x = np.zeros(n_features, dtype=np.float64)
        coef_y = np.zeros(n_features, dtype=np.float64)
        coef_x[x_cols] = reg_x.coef_
        coef_y[y_cols] = reg_y.coef_

        self._mean = scaler.mean_.copy()
        self._scale = np.where(scaler.scale_ < 1e-8, 1.0, scaler.scale_)
        self._coef_x = coef_x
        self._intercept_x = float(reg_x.intercept_)
        self._coef_y = coef_y
        self._intercept_y = float(reg_y.intercept_)
        self.version = CALIBRATION_VERSION

        mean_err, err_x, err_y = self._evaluate_error(x, y, pids, best_ax, best_ay, x_cols, y_cols)
        return CalibrationMetrics(
            num_samples=len(x),
            mean_error_px=mean_err,
            error_pct_width=(mean_err / max(self.screen_width, 1)) * 100.0,
            alpha_x=best_ax,
            alpha_y=best_ay,
            mean_error_x_px=err_x,
            mean_error_y_px=err_y,
        )

    def _select_alphas_lopo(
        self,
        x: np.ndarray,
        y: np.ndarray,
        point_ids: np.ndarray | None,
        alphas: np.ndarray,
        x_cols: list[int],
        y_cols: list[int],
    ) -> tuple[float, float]:
        if point_ids is None or len(np.unique(point_ids)) < 4:
            return 10.0, 10.0

        logo = LeaveOneGroupOut()
        splits = list(logo.split(x, y, groups=point_ids))
        best_ax, best_sse_x = float(alphas[0]), float("inf")
        best_ay, best_sse_y = float(alphas[0]), float("inf")

        for alpha in alphas:
            sse_x = 0.0
            sse_y = 0.0
            for tr, va in splits:
                sc = StandardScaler()
                x_tr = sc.fit_transform(x[tr])
                x_va = sc.transform(x[va])
                px = Ridge(alpha=float(alpha)).fit(x_tr[:, x_cols], y[tr, 0]).predict(x_va[:, x_cols])
                py = Ridge(alpha=float(alpha)).fit(x_tr[:, y_cols], y[tr, 1]).predict(x_va[:, y_cols])
                sse_x += float(np.sum((px - y[va, 0]) ** 2))
                sse_y += float(np.sum((py - y[va, 1]) ** 2))
            if sse_x < best_sse_x:
                best_sse_x, best_ax = sse_x, float(alpha)
            if sse_y < best_sse_y:
                best_sse_y, best_ay = sse_y, float(alpha)

        return best_ax, best_ay

    def _evaluate_error(
        self,
        x: np.ndarray,
        y: np.ndarray,
        point_ids: np.ndarray | None,
        alpha_x: float,
        alpha_y: float,
        x_cols: list[int],
        y_cols: list[int],
    ) -> tuple[float, float, float]:
        if point_ids is None or len(np.unique(point_ids)) < 4:
            preds = np.array([self.predict(row, clamp=False) for row in x])
            diffs = preds - y
            return (
                float(np.mean(np.linalg.norm(diffs, axis=1))),
                float(np.mean(np.abs(diffs[:, 0]))),
                float(np.mean(np.abs(diffs[:, 1]))),
            )

        errs: list[float] = []
        errs_x: list[float] = []
        errs_y: list[float] = []
        logo = LeaveOneGroupOut()
        for tr, va in logo.split(x, y, groups=point_ids):
            sc = StandardScaler()
            x_tr = sc.fit_transform(x[tr])
            x_va = sc.transform(x[va])
            px = Ridge(alpha=alpha_x).fit(x_tr[:, x_cols], y[tr, 0]).predict(x_va[:, x_cols])
            py = Ridge(alpha=alpha_y).fit(x_tr[:, y_cols], y[tr, 1]).predict(x_va[:, y_cols])
            pred = np.column_stack([px, py])
            diff = pred - y[va]
            errs.extend(np.linalg.norm(diff, axis=1).tolist())
            errs_x.extend(np.abs(diff[:, 0]).tolist())
            errs_y.extend(np.abs(diff[:, 1]).tolist())
        return float(np.mean(errs)), float(np.mean(errs_x)), float(np.mean(errs_y))

    def predict(self, feature_vec: np.ndarray, clamp: bool = True) -> tuple[float, float]:
        if not self.is_fitted or self._mean is None or self._scale is None:
            raise RuntimeError("Calibrator is not fitted yet.")
        vec = np.asarray(feature_vec, dtype=np.float64).ravel()
        if vec.shape[0] != self.feature_dim:
            raise ValueError(
                f"Feature dimension mismatch: got {vec.shape[0]}, expected {self.feature_dim} "
                f"(calibration mode={self.feature_mode}). Please re-run `vision calibrate`."
            )
        std = (vec - self._mean) / self._scale
        sx = float(np.dot(std, self._coef_x) + self._intercept_x)
        sy = float(np.dot(std, self._coef_y) + self._intercept_y)
        if clamp:
            sx = float(np.clip(sx, 0.0, float(self.screen_width - 1)))
            sy = float(np.clip(sy, 0.0, float(self.screen_height - 1)))
        return sx, sy

    def save(self, path: Path) -> None:
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted calibrator.")
        payload = {
            "version": self.version,
            "screen_width": self.screen_width,
            "screen_height": self.screen_height,
            "feature_mode": self.feature_mode,
            "mean": self._mean.tolist(),
            "scale": self._scale.tolist(),
            "coef_x": self._coef_x.tolist(),
            "intercept_x": self._intercept_x,
            "coef_y": self._coef_y.tolist(),
            "intercept_y": self._intercept_y,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "GazeCalibrator":
        payload = json.loads(path.read_text(encoding="utf-8"))
        cal = cls(
            screen_width=int(payload["screen_width"]),
            screen_height=int(payload["screen_height"]),
            feature_mode=str(payload.get("feature_mode", "mediapipe_baseline")),
            version=int(payload.get("version", 1)),
        )
        cal._mean = np.asarray(payload["mean"], dtype=np.float64)
        cal._scale = np.asarray(payload["scale"], dtype=np.float64)
        cal._coef_x = np.asarray(payload["coef_x"], dtype=np.float64)
        cal._intercept_x = float(payload["intercept_x"])
        cal._coef_y = np.asarray(payload["coef_y"], dtype=np.float64)
        cal._intercept_y = float(payload["intercept_y"])
        return cal


def generate_calibration_grid(
    width: int,
    height: int,
    margin_ratio: float = 0.07,
) -> list[tuple[int, int]]:
    """Return 13-point calibration coordinates (3x3 outer grid + 4 inner quadrant midpoints)."""
    xs = [
        int(round(width * margin_ratio)),
        int(round(width * 0.5)),
        int(round(width * (1.0 - margin_ratio))),
    ]
    ys = [
        int(round(height * margin_ratio)),
        int(round(height * 0.5)),
        int(round(height * (1.0 - margin_ratio))),
    ]
    points: list[tuple[int, int]] = []
    for y in ys:
        for x in xs:
            points.append((x, y))

    for ry in (0.28, 0.72):
        for rx in (0.28, 0.72):
            points.append((int(round(width * rx)), int(round(height * ry))))
    return points
