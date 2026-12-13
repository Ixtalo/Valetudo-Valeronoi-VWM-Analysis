"""Interpolated signal grid plus floor/wall masks and display bounds."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import griddata


class SignalGrid:
    """Regular grid of interpolated signal values with floor and wall masks.

    Multiple visualizations (heatmap, dead zones, gradient, coverage) share the
    same grid, so building it is centralized here.
    """

    def __init__(
        self,
        x_min,
        x_max,
        y_min,
        y_max,
        floor_mask,
        wall_mask,
        grid_signal,
        interp_method: str = "linear+nearest",
    ):
        self.x_min = x_min
        self.x_max = x_max
        self.y_min = y_min
        self.y_max = y_max
        self.width = x_max - x_min + 1
        self.height = y_max - y_min + 1
        self.floor_mask = floor_mask
        self.wall_mask = wall_mask
        self.grid_signal = grid_signal
        # Fix 4: track which interpolation method was used
        self.interp_method = interp_method

    @property
    def extent(self) -> list[int]:
        """Matplotlib imshow extent (origin='upper')."""
        return [self.x_min, self.x_max, self.y_max, self.y_min]

    # ─── Construction ──────────────────────────────────────────────────────────

    @classmethod
    def from_result(cls, result, pad: int = 10) -> "SignalGrid":
        """Build a full grid (bounds + masks + interpolation) from a result."""
        x_min, x_max, y_min, y_max = cls.compute_bounds(result, pad)
        width = x_max - x_min + 1
        height = y_max - y_min + 1
        floor_mask, wall_mask = cls.build_masks(
            result.segment_map, x_min, y_min, width, height
        )
        # Fix 4: unpack the (grid_signal, interp_method) tuple
        grid_signal, interp_method = cls.interpolate(
            result.raw_points, result.transform, x_min, y_min, width, height
        )
        return cls(
            x_min,
            x_max,
            y_min,
            y_max,
            floor_mask,
            wall_mask,
            grid_signal,
            interp_method,
        )

    @staticmethod
    def compute_bounds(result, pad: int = 10) -> tuple[int, int, int, int]:
        """Compute display bounds (with padding) covering segments and points."""
        all_segment_pixels = result.segment_map.all_pixels
        pixel_coords = result.transform.apply_batch(result.raw_points)

        seg_xs = np.array([p[0] for p in all_segment_pixels])
        seg_ys = np.array([p[1] for p in all_segment_pixels])

        x_min = int(min(seg_xs.min(), pixel_coords[:, 0].min())) - pad
        x_max = int(max(seg_xs.max(), pixel_coords[:, 0].max())) + pad
        y_min = int(min(seg_ys.min(), pixel_coords[:, 1].min())) - pad
        y_max = int(max(seg_ys.max(), pixel_coords[:, 1].max())) + pad
        return x_min, x_max, y_min, y_max

    @staticmethod
    def build_masks(segment_map, x_min, y_min, width, height):
        """Build boolean masks for floor area and walls, given grid bounds."""
        floor_mask = np.zeros((height, width), dtype=bool)
        for px, py in segment_map.all_pixels:
            ix, iy = px - x_min, py - y_min
            if 0 <= ix < width and 0 <= iy < height:
                floor_mask[iy, ix] = True

        wall_mask = np.zeros((height, width), dtype=bool)
        for px, py in segment_map.walls:
            ix, iy = px - x_min, py - y_min
            if 0 <= ix < width and 0 <= iy < height:
                wall_mask[iy, ix] = True

        return floor_mask, wall_mask

    @staticmethod
    def interpolate(
        raw_points, transform, x_min, y_min, width, height
    ) -> tuple[np.ndarray, str]:
        """Interpolate measurement points onto a regular grid.

        Uses linear interpolation with nearest-neighbor fallback for areas
        outside the convex hull of measurement points.

        Fix 4: Returns (grid_signal, interp_method) where interp_method is one of:
          "linear+nearest"   – linear with nearest fallback (reliable)
          "nearest_only"     – only nearest-neighbor (may be unreliable)
          "constant_fallback"– no measurements, filled with constant
        """
        pixel_coords = transform.apply_batch(raw_points)
        meas_signals = np.array([p.signal for p in raw_points])

        meas_x_local = pixel_coords[:, 0] - x_min
        meas_y_local = pixel_coords[:, 1] - y_min

        grid_x, grid_y = np.meshgrid(np.arange(width), np.arange(height))

        # Check if linear interpolation is feasible (>=4 non-collinear points)
        can_linear = len(raw_points) >= 4
        if can_linear:
            pts_mat = np.column_stack([meas_x_local, meas_y_local])
            centered = pts_mat - pts_mat.mean(axis=0)
            try:
                _, s, _ = np.linalg.svd(centered, full_matrices=False)
                if s.min() < 1e-10:
                    can_linear = False
            except np.linalg.LinAlgError:
                can_linear = False

        if can_linear:
            grid_signal = griddata(
                (meas_x_local, meas_y_local),
                meas_signals,
                (grid_x, grid_y),
                method="linear",
            )
            grid_nearest = griddata(
                (meas_x_local, meas_y_local),
                meas_signals,
                (grid_x, grid_y),
                method="nearest",
            )
            nan_mask = np.isnan(grid_signal)
            grid_signal[nan_mask] = grid_nearest[nan_mask]
            interp_method = "linear+nearest"
        elif len(raw_points) >= 1:
            grid_signal = griddata(
                (meas_x_local, meas_y_local),
                meas_signals,
                (grid_x, grid_y),
                method="nearest",
            )
            interp_method = "nearest_only"
        else:
            grid_signal = np.full((height, width), -80.0)
            interp_method = "constant_fallback"

        return grid_signal, interp_method
