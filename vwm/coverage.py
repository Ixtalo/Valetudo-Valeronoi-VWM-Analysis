"""Coverage statistics, dead-zone detection, gradient and AP suggestion."""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.ndimage import label as ndimage_label

from .config import (
    MIN_DEAD_ZONE_PIXELS,
    SIGNAL_DEAD_THRESHOLD,
    SIGNAL_GOOD_THRESHOLD,
    SIGNAL_WEAK_THRESHOLD,
)


class CoverageAnalyzer:
    """Analyze a SignalGrid for coverage quality, dead zones and gradients."""

    def __init__(
        self,
        good_threshold: float = SIGNAL_GOOD_THRESHOLD,
        weak_threshold: float = SIGNAL_WEAK_THRESHOLD,
        dead_threshold: float = SIGNAL_DEAD_THRESHOLD,
    ) -> None:
        self.good = good_threshold
        self.weak = weak_threshold
        self.dead = dead_threshold

    def coverage_stats(self, grid) -> dict:
        """Compute coverage percentages across the floor plan."""
        floor_signals = grid.grid_signal[grid.floor_mask]
        total_pixels = len(floor_signals)
        if total_pixels == 0:
            return {"total_pixels": 0}

        n_good = int(np.sum(floor_signals >= self.good))
        n_moderate = int(
            np.sum((floor_signals < self.good) & (floor_signals >= self.weak))
        )
        n_weak = int(np.sum((floor_signals < self.weak) & (floor_signals >= self.dead)))
        n_dead = int(np.sum(floor_signals < self.dead))

        return {
            "total_pixels": total_pixels,
            "good": {"count": n_good, "pct": 100.0 * n_good / total_pixels},
            "moderate": {"count": n_moderate, "pct": 100.0 * n_moderate / total_pixels},
            "weak": {"count": n_weak, "pct": 100.0 * n_weak / total_pixels},
            "dead": {"count": n_dead, "pct": 100.0 * n_dead / total_pixels},
            "mean_signal": float(np.mean(floor_signals)),
            "coverage_good_pct": 100.0 * n_good / total_pixels,
            "coverage_usable_pct": 100.0 * (n_good + n_moderate) / total_pixels,
        }

    def dead_zones(self, grid, min_size: int = MIN_DEAD_ZONE_PIXELS) -> list[dict]:
        """Find connected regions of dead signal below threshold.

        Uses scipy.ndimage.label to identify connected components.
        Only reports zones larger than min_size pixels (largest first).
        """
        dead_mask = (grid.grid_signal < self.dead) & grid.floor_mask
        labeled_array, num_features = ndimage_label(dead_mask)

        zones = []
        for zone_id in range(1, num_features + 1):
            zone_pixels = labeled_array == zone_id
            zone_size = int(np.sum(zone_pixels))
            if zone_size < min_size:
                continue
            ys, xs = np.where(zone_pixels)
            zones.append(
                {
                    "id": zone_id,
                    "size_pixels": zone_size,
                    "centroid": (float(np.mean(xs)), float(np.mean(ys))),
                    "mean_signal": float(np.mean(grid.grid_signal[zone_pixels])),
                }
            )

        return sorted(zones, key=lambda z: z["size_pixels"], reverse=True)

    def optimal_ap_position(self, grid, threshold: Optional[float] = None):
        """Suggest optimal position for a new AP/repeater.

        Computes the weighted centroid of all weak-signal floor pixels, weighted
        by how far below threshold each pixel is. Returns (x, y) in grid-local
        coordinates, or None if no weak areas exist.
        """
        threshold = self.weak if threshold is None else threshold
        weak_mask = (grid.grid_signal < threshold) & grid.floor_mask
        if not np.any(weak_mask):
            return None

        ys, xs = np.where(weak_mask)
        weights = np.maximum(threshold - grid.grid_signal[weak_mask], 0)
        if weights.sum() < 1e-6:
            return None
        return (
            float(np.average(xs, weights=weights)),
            float(np.average(ys, weights=weights)),
        )

    def signal_gradient(self, grid):
        """Compute signal gradient magnitude and direction across the floor plan.

        Returns (gradient_magnitude, gradient_x, gradient_y), masked to floor area.
        """
        # numpy is row-major, so gradient yields (dy, dx)
        grad_y, grad_x = np.gradient(grid.grid_signal)
        magnitude = np.sqrt(grad_x**2 + grad_y**2)

        magnitude_masked = np.where(grid.floor_mask, magnitude, 0.0)
        grad_x_masked = np.where(grid.floor_mask, grad_x, 0.0)
        grad_y_masked = np.where(grid.floor_mask, grad_y, 0.0)
        return magnitude_masked, grad_x_masked, grad_y_masked
