"""Outlier filtering for measurement points."""

from __future__ import annotations

import numpy as np

from .config import (
    MIN_FENCE_WIDTH_DBM,
    MIN_POINTS_FOR_FILTERING,
    SIGNAL_IQR_FACTOR,
    SPATIAL_Z_THRESHOLD,
)


class OutlierFilter:
    """Remove outlier measurements using two independent criteria.

    Filter 1 - Spatial (MAD-based):
        Points whose x or y coordinate has a modified Z-score > threshold.
    Filter 2 - Signal (IQR-based):
        Points beyond Tukey fences: [Q1 - k*IQR, Q3 + k*IQR].

    Both filters are SKIPPED for small datasets (< MIN_POINTS_FOR_FILTERING).
    """

    def __init__(
        self,
        spatial_z: float = SPATIAL_Z_THRESHOLD,
        signal_iqr_factor: float = SIGNAL_IQR_FACTOR,
    ) -> None:
        self.spatial_z = spatial_z
        self.signal_iqr_factor = signal_iqr_factor

    def filter(self, points: list) -> tuple[list, dict]:
        """Return (kept_points, info_dict)."""
        n_before = len(points)
        info = {
            "total_before": n_before,
            "total_after": n_before,
            "spatial_removed": 0,
            "signal_removed": 0,
            "skipped": False,
        }

        if n_before < MIN_POINTS_FOR_FILTERING:
            info["skipped"] = True
            return points, info

        # Step 1: Spatial outlier detection (MAD-based modified Z-score)
        xs = np.array([p.x for p in points], dtype=float)
        ys = np.array([p.y for p in points], dtype=float)

        keep_spatial = self._mad_mask(xs) & self._mad_mask(ys)
        points = [p for p, keep in zip(points, keep_spatial) if keep]
        info["spatial_removed"] = n_before - len(points)

        # Step 2: Signal strength filtering (Tukey IQR fences)
        if len(points) >= MIN_POINTS_FOR_FILTERING:
            signals = np.array([p.signal for p in points])
            q1, q3 = np.percentile(signals, [25, 75])
            iqr = q3 - q1
            fence_half = max(self.signal_iqr_factor * iqr, MIN_FENCE_WIDTH_DBM)
            lower_fence = q1 - fence_half
            upper_fence = q3 + fence_half

            before_signal = len(points)
            points = [p for p in points if lower_fence <= p.signal <= upper_fence]
            info["signal_removed"] = before_signal - len(points)
            info["signal_fences"] = (float(lower_fence), float(upper_fence))

        info["total_after"] = len(points)
        return points, info

    def _mad_mask(self, values: np.ndarray) -> np.ndarray:
        """Boolean mask: True = keep. Uses Median Absolute Deviation."""
        median = np.median(values)
        mad = np.median(np.abs(values - median))
        scaled_mad = mad * 1.4826  # Normalize to std equivalent
        if scaled_mad < 1e-6:
            return np.ones(len(values), dtype=bool)
        modified_z = np.abs(values - median) / scaled_mad
        return modified_z <= self.spatial_z
