"""Coordinate transform between measurement space and pixel space."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CoordinateTransform:
    """Affine transform (uniform scale + offset) from measurement to pixel space."""

    scale: float = 1.0
    offset_x: float = 0.0
    offset_y: float = 0.0
    method: str = "default"
    hits: int = 0

    def apply(self, mx: float, my: float) -> tuple[float, float]:
        """Transform a single measurement coordinate to pixel space."""
        return mx / self.scale + self.offset_x, my / self.scale + self.offset_y

    def apply_batch(self, points) -> np.ndarray:
        """Transform all measurement points to pixel space at once (Nx2 array)."""
        if not points:
            return np.empty((0, 2))
        coords = np.array([[p.x, p.y] for p in points], dtype=float)
        offset = np.array([self.offset_x, self.offset_y])
        return coords / self.scale + offset


class TransformDetector:
    """Auto-detect the coordinate transformation from measurement to pixel space.

    The problem: .vwm files may store measurement coordinates either in pixel
    units (matching segment pixels directly) or in map units (needing division
    by pixelSize). Additionally, there may be an offset.
    """

    # Stop early once we reach this fraction of the maximum achievable score.
    EARLY_EXIT_FRACTION = 0.9

    def detect(
        self,
        measurements: list[dict],
        all_pixels: set[tuple[int, int]],
        dilated_pixels: set[tuple[int, int]],
        pixel_size: int,
    ) -> CoordinateTransform:
        """Try several strategies (best wins) and return the winning transform.

        Strategy order:
          1. Direct (scale=1, offset=0)
          2. Map-to-pixel (scale=pixelSize, offset=0)
          3. Direct + center-alignment offset
          4. Map-to-pixel + center-alignment offset
          5. Fine-tune: grid search +/-10px around best result

        Scoring uses the pre-dilated pixel set for fast fuzzy matching:
          - Exact pixel hit: 3 points
          - Hit within tolerance radius: 1 point
        """
        if not measurements or not all_pixels:
            return CoordinateTransform(method="default")

        valid_meas = [m for m in measurements if m.get("data")]
        if not valid_meas:
            return CoordinateTransform(method="no_measurements")

        # Compute bounding-box centers for alignment strategies
        seg_xs = [p[0] for p in all_pixels]
        seg_ys = [p[1] for p in all_pixels]
        seg_cx = (min(seg_xs) + max(seg_xs)) / 2.0
        seg_cy = (min(seg_ys) + max(seg_ys)) / 2.0

        meas_xs = [m["x"] for m in valid_meas]
        meas_ys = [m["y"] for m in valid_meas]
        meas_cx = (min(meas_xs) + max(meas_xs)) / 2.0
        meas_cy = (min(meas_ys) + max(meas_ys)) / 2.0

        # Maximum possible score (used for early exit when near-perfect)
        max_possible = len(valid_meas) * 3
        threshold = max_possible * self.EARLY_EXIT_FRACTION

        def count_hits(scale: float, off_x: float, off_y: float) -> int:
            """Score a transform: exact hit = 3, within dilated tolerance = 1."""
            hits = 0
            for m in valid_meas:
                px = int(m["x"] / scale + off_x)
                py = int(m["y"] / scale + off_y)
                if (px, py) in all_pixels:
                    hits += 3
                elif (px, py) in dilated_pixels:
                    hits += 1
            return hits

        # --- Strategy 1: Direct (measurements already in pixel coords) ---
        best = CoordinateTransform(1.0, 0.0, 0.0, "direct", count_hits(1.0, 0.0, 0.0))
        if best.hits >= threshold:
            return best

        # --- Strategy 2: Map-to-pixel (divide by pixelSize) ---
        hits2 = count_hits(float(pixel_size), 0.0, 0.0)
        if hits2 > best.hits:
            best = CoordinateTransform(
                float(pixel_size), 0.0, 0.0, "map_to_pixel", hits2
            )
        if best.hits >= threshold:
            return best

        # --- Strategy 3: Direct + center-alignment offset ---
        off_x_direct = seg_cx - meas_cx
        off_y_direct = seg_cy - meas_cy
        hits3 = count_hits(1.0, off_x_direct, off_y_direct)
        if hits3 > best.hits:
            best = CoordinateTransform(
                1.0, off_x_direct, off_y_direct, "direct+offset", hits3
            )
        if best.hits >= threshold:
            return best

        # --- Strategy 4: Map-to-pixel + center-alignment offset ---
        off_x_scaled = seg_cx - meas_cx / pixel_size
        off_y_scaled = seg_cy - meas_cy / pixel_size
        hits4 = count_hits(float(pixel_size), off_x_scaled, off_y_scaled)
        if hits4 > best.hits:
            best = CoordinateTransform(
                float(pixel_size), off_x_scaled, off_y_scaled, "scaled+offset", hits4
            )
        if best.hits >= threshold:
            return best

        # --- Strategy 5: Fine-tune grid search around best offset (+/-10px, step 2) ---
        # Fix 5: build tuned_method ONCE before the loop to prevent "+tuned+tuned+..." accumulation
        if best.hits > 0:
            base_scale, base_ox, base_oy = best.scale, best.offset_x, best.offset_y
            tuned_method = best.method + "+tuned"
            for dx in range(-10, 11, 2):
                for dy in range(-10, 11, 2):
                    h = count_hits(base_scale, base_ox + dx, base_oy + dy)
                    if h > best.hits:
                        best = CoordinateTransform(
                            base_scale,
                            base_ox + dx,
                            base_oy + dy,
                            tuned_method,
                            h,
                        )
                        if best.hits >= threshold:
                            return best

        return best
