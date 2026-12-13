"""Per-scan spatial visualizations (heatmap, contour, gradient, etc.)."""

from __future__ import annotations

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, Normalize, TwoSlopeNorm
from scipy.ndimage import binary_dilation

from ..config import (
    FSPL_EXPONENT_FREESPACE,
    HEATMAP_POINT_RADIUS,
    ISO_LEVELS,
    SIGNAL_DEAD_THRESHOLD,
    SIGNAL_GOOD_THRESHOLD,
    SIGNAL_WEAK_THRESHOLD,
)
from ..coverage import CoverageAnalyzer
from ..grid import SignalGrid
from ..signal_models import BandwidthEstimator, PathLossModel
from .base import BaseVisualizer


class HeatmapVisualizer(BaseVisualizer):
    """WiFi signal heatmap overlaid on the floor plan.

    Layers: floor background -> heatmap -> walls -> scatter -> labels -> extremes.
    """

    name = "heatmap"
    min_points = 1

    def render(self, result, output_path: str) -> None:
        if not self._has_enough_points(result):
            print(f"  ! No measurement points for heatmap ({result.label})")
            return
        if not result.segment_map.all_pixels:
            print(f"  ! No segment pixels for heatmap ({result.label})")
            return

        grid = SignalGrid.from_result(result)
        transform = result.transform
        pixel_coords = transform.apply_batch(result.raw_points)
        meas_signals = np.array([p.signal for p in result.raw_points])

        # Build measurement region (disk around each point)
        measurement_seeds = np.zeros((grid.height, grid.width), dtype=bool)
        for px, py in pixel_coords:
            ix, iy = int(px) - grid.x_min, int(py) - grid.y_min
            if 0 <= ix < grid.width and 0 <= iy < grid.height:
                measurement_seeds[iy, ix] = True

        disk_kernel = self._disk_kernel(HEATMAP_POINT_RADIUS)
        measurement_region = binary_dilation(measurement_seeds, structure=disk_kernel)
        display_mask = grid.floor_mask | measurement_region
        grid_signal_masked = np.ma.masked_where(~display_mask, grid.grid_signal)

        fig, ax = plt.subplots(1, 1, figsize=(12, 10))
        norm = Normalize(vmin=meas_signals.min() - 5, vmax=meas_signals.max() + 5)

        im = ax.imshow(
            grid_signal_masked,
            origin="upper",
            cmap="RdYlGn",
            norm=norm,
            interpolation="bilinear",
            extent=grid.extent,
        )

        # Floor plan outline
        floor_display = np.ma.masked_where(
            ~grid.floor_mask, np.ones((grid.height, grid.width)) * 0.9
        )
        ax.imshow(
            floor_display,
            origin="upper",
            cmap="gray",
            alpha=0.2,
            extent=grid.extent,
            vmin=0,
            vmax=1,
        )

        self._draw_walls(ax, grid)

        # Measurement points scatter
        ax.scatter(
            pixel_coords[:, 0],
            pixel_coords[:, 1],
            c=meas_signals,
            cmap="RdYlGn",
            norm=norm,
            edgecolors="black",
            linewidths=0.5,
            s=30,
            zorder=5,
        )

        self._draw_room_labels(ax, result.segment_map.segments)

        # Best/worst markers
        if result.best_point:
            bp = result.best_point
            bp_px, bp_py = transform.apply(bp.x, bp.y)
            ax.plot(
                bp_px,
                bp_py,
                "g^",
                markersize=14,
                zorder=11,
                label=f"Best: {bp.signal:.0f} dBm",
            )
        if result.worst_point:
            wp = result.worst_point
            wp_px, wp_py = transform.apply(wp.x, wp.y)
            ax.plot(
                wp_px,
                wp_py,
                "rv",
                markersize=14,
                zorder=11,
                label=f"Worst: {wp.signal:.0f} dBm",
            )

        # Robot and charger
        for entity in result.vmap.get("entities", []):
            pts = entity.get("points", [])
            etype = entity.get("type", "")
            if len(pts) < 2:
                continue
            ex, ey = pts[0] / result.pixel_size, pts[1] / result.pixel_size
            if etype == "robot_position":
                ax.plot(ex, ey, "bo", markersize=10, zorder=12, label="Robot")
            elif etype == "charger_location":
                ax.plot(ex, ey, "ks", markersize=10, zorder=12, label="Charger")

        cbar = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
        cbar.set_label("Signal Strength (dBm)", fontsize=11)

        ax.set_title(
            f"WiFi Heatmap - {result.label} ({len(result.raw_points)} pts, "
            f"transform: {transform.method})",
            fontsize=12,
            fontweight="bold",
        )
        ax.set_xlabel("X (pixels)")
        ax.set_ylabel("Y (pixels)")
        ax.legend(loc="upper right", fontsize=9)
        ax.set_aspect("equal")

        self._save(fig, output_path, f"  Heatmap saved: {output_path}")


class IsoLineVisualizer(BaseVisualizer):
    """Contour map with iso-lines at fixed dBm levels (classic coverage map)."""

    name = "isolines"
    min_points = 3

    def render(self, result, output_path: str) -> None:
        if not self._has_enough_points(result):
            return

        grid = SignalGrid.from_result(result)
        grid_masked = np.where(grid.floor_mask, grid.grid_signal, np.nan)

        fig, ax = plt.subplots(1, 1, figsize=(12, 10))
        ax.imshow(
            grid.floor_mask.astype(float),
            origin="upper",
            cmap="gray",
            alpha=0.3,
            extent=grid.extent,
        )

        X = np.linspace(grid.x_min, grid.x_max, grid.width)
        Y = np.linspace(grid.y_min, grid.y_max, grid.height)
        contourf = ax.contourf(
            X,
            Y,
            grid_masked,
            levels=ISO_LEVELS + [0],
            cmap="RdYlGn",
            alpha=0.6,
            extend="both",
        )
        contour = ax.contour(
            X,
            Y,
            grid_masked,
            levels=ISO_LEVELS,
            colors="black",
            linewidths=1.0,
            alpha=0.7,
        )
        ax.clabel(contour, inline=True, fontsize=9, fmt="%d dBm")

        self._draw_walls(ax, grid)
        self._draw_room_labels(ax, result.segment_map.segments)

        cbar = fig.colorbar(contourf, ax=ax, shrink=0.8)
        cbar.set_label("Signal Strength (dBm)")
        ax.set_title(
            f"WiFi Coverage Contour Map - {result.label}",
            fontsize=12,
            fontweight="bold",
        )
        ax.set_xlabel("X (pixels)")
        ax.set_ylabel("Y (pixels)")
        ax.set_aspect("equal")

        self._save(fig, output_path, f"  Iso-line map saved: {output_path}")


class GradientVisualizer(BaseVisualizer):
    """Signal gradient magnitude map with direction arrows (points toward AP)."""

    name = "gradient"
    min_points = 4

    def render(self, result, output_path: str) -> None:
        if not self._has_enough_points(result):
            return

        grid = SignalGrid.from_result(result)
        magnitude, grad_x, grad_y = CoverageAnalyzer().signal_gradient(grid)
        magnitude_masked = np.ma.masked_where(~grid.floor_mask, magnitude)

        fig, ax = plt.subplots(1, 1, figsize=(12, 10))
        im = ax.imshow(
            magnitude_masked,
            origin="upper",
            cmap="hot",
            extent=grid.extent,
            interpolation="bilinear",
        )

        # Overlay gradient arrows (subsampled for readability)
        step = max(grid.width, grid.height) // 20  # ~20 arrows per axis
        if step > 0:
            Y_idx, X_idx = np.mgrid[0 : grid.height : step, 0 : grid.width : step]
            gx_sub = grad_x[::step, ::step]
            gy_sub = grad_y[::step, ::step]
            fm_sub = grid.floor_mask[::step, ::step]
            X_world = X_idx + grid.x_min
            Y_world = Y_idx + grid.y_min
            ax.quiver(
                X_world[fm_sub],
                Y_world[fm_sub],
                gx_sub[fm_sub],
                -gy_sub[fm_sub],  # Flip Y for display
                color="cyan",
                alpha=0.6,
                scale=None,
                width=0.003,
            )

        self._draw_walls(ax, grid, alpha=0.5)

        cbar = fig.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label("Gradient Magnitude (dBm/pixel)")
        ax.set_title(
            f"Signal Gradient Map - {result.label}\n"
            f"(Arrows point toward stronger signal / AP direction)",
            fontsize=11,
            fontweight="bold",
        )
        ax.set_xlabel("X (pixels)")
        ax.set_ylabel("Y (pixels)")
        ax.set_aspect("equal")

        self._save(fig, output_path, f"  Gradient map saved: {output_path}")


class DeadZoneVisualizer(BaseVisualizer):
    """Map highlighting dead zones plus the suggested optimal repeater position."""

    name = "deadzones"
    min_points = 3

    def render(self, result, output_path: str) -> None:
        if not self._has_enough_points(result):
            return

        grid = SignalGrid.from_result(result)
        analyzer = CoverageAnalyzer()
        dead_zones = analyzer.dead_zones(grid)
        ap_suggestion = analyzer.optimal_ap_position(grid)

        fig, ax = plt.subplots(1, 1, figsize=(12, 10))

        grid_floor = np.ma.masked_where(~grid.floor_mask, grid.grid_signal)
        ax.imshow(
            grid_floor, origin="upper", cmap="RdYlGn", alpha=0.4, extent=grid.extent
        )

        # Dead zones in red
        dead_mask = (grid.grid_signal < SIGNAL_DEAD_THRESHOLD) & grid.floor_mask
        dead_display = np.ma.masked_where(
            ~dead_mask, np.ones((grid.height, grid.width))
        )
        ax.imshow(
            dead_display,
            origin="upper",
            cmap="Reds",
            alpha=0.7,
            extent=grid.extent,
            vmin=0,
            vmax=1,
        )

        # Weak zones in orange
        weak_mask = (
            (grid.grid_signal < SIGNAL_WEAK_THRESHOLD)
            & (grid.grid_signal >= SIGNAL_DEAD_THRESHOLD)
            & grid.floor_mask
        )
        weak_display = np.ma.masked_where(
            ~weak_mask, np.ones((grid.height, grid.width))
        )
        ax.imshow(
            weak_display,
            origin="upper",
            cmap="Oranges",
            alpha=0.4,
            extent=grid.extent,
            vmin=0,
            vmax=1,
        )

        self._draw_walls(ax, grid)

        for dz in dead_zones:
            cx, cy = dz["centroid"]
            ax.plot(
                cx + grid.x_min,
                cy + grid.y_min,
                "rx",
                markersize=12,
                markeredgewidth=3,
                zorder=10,
            )
            ax.annotate(
                f"Zone {dz['id']}\n{dz['size_pixels']}px\n{dz['mean_signal']:.0f}dBm",
                xy=(cx + grid.x_min, cy + grid.y_min),
                xytext=(10, 10),
                textcoords="offset points",
                fontsize=8,
                color="darkred",
                fontweight="bold",
                zorder=11,
                arrowprops=dict(arrowstyle="->", color="red", lw=1.5),
            )

        if ap_suggestion:
            sx, sy = ap_suggestion
            ax.plot(
                sx + grid.x_min,
                sy + grid.y_min,
                "m*",
                markersize=20,
                zorder=12,
                label="Suggested Repeater Position",
            )
            ax.annotate(
                "Place\nRepeater\nHere",
                xy=(sx + grid.x_min, sy + grid.y_min),
                xytext=(15, -20),
                textcoords="offset points",
                fontsize=9,
                fontweight="bold",
                color="purple",
                zorder=12,
            )

        self._draw_room_labels(ax, result.segment_map.segments)

        ax.set_title(
            f"Dead Zone Analysis - {result.label}\n"
            f"Red: <{SIGNAL_DEAD_THRESHOLD}dBm | Orange: <{SIGNAL_WEAK_THRESHOLD}dBm | "
            f"{len(dead_zones)} dead zone(s) found",
            fontsize=11,
            fontweight="bold",
        )
        ax.set_xlabel("X (pixels)")
        ax.set_ylabel("Y (pixels)")
        if ap_suggestion:
            ax.legend(loc="upper right", fontsize=10)
        ax.set_aspect("equal")

        self._save(fig, output_path, f"  Dead zone map saved: {output_path}")


class BandwidthVisualizer(BaseVisualizer):
    """Map showing estimated throughput (Mbps) instead of raw dBm."""

    name = "bandwidth"
    min_points = 3

    def render(self, result, output_path: str) -> None:
        if not self._has_enough_points(result):
            return

        grid = SignalGrid.from_result(result)
        bw_func = np.vectorize(BandwidthEstimator.estimate)
        grid_bandwidth = bw_func(grid.grid_signal)
        grid_bw_masked = np.ma.masked_where(~grid.floor_mask, grid_bandwidth)

        fig, ax = plt.subplots(1, 1, figsize=(12, 10))
        im = ax.imshow(
            grid_bw_masked,
            origin="upper",
            cmap="YlGnBu",
            interpolation="bilinear",
            extent=grid.extent,
        )

        self._draw_walls(ax, grid)

        # Room labels with estimated bandwidth suffix
        extra = {}
        for seg_id in result.segment_map.segments:
            if seg_id in result.room_stats:
                mean_sig = result.room_stats[seg_id]["mean"]
                extra[seg_id] = f"\n~{BandwidthEstimator.estimate(mean_sig):.0f} Mbps"
        self._draw_room_labels(ax, result.segment_map.segments, extra=extra)

        cbar = fig.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label("Estimated Throughput (Mbps)")
        ax.set_title(
            f"Estimated WiFi Bandwidth - {result.label}\n(Approximate 802.11ac/ax rates)",
            fontsize=11,
            fontweight="bold",
        )
        ax.set_xlabel("X (pixels)")
        ax.set_ylabel("Y (pixels)")
        ax.set_aspect("equal")

        self._save(fig, output_path, f"  Bandwidth map saved: {output_path}")


class CoverageSummaryVisualizer(BaseVisualizer):
    """Coverage summary: color-coded quality zones plus a pie chart inset."""

    name = "coverage"
    min_points = 3

    def render(self, result, output_path: str) -> None:
        if not self._has_enough_points(result):
            return

        grid = SignalGrid.from_result(result)
        coverage = CoverageAnalyzer().coverage_stats(grid)
        if coverage["total_pixels"] == 0:
            return

        # Create categorical zone map: 3=Good 2=Moderate 1=Weak 0=Dead
        zone_map = np.full((grid.height, grid.width), np.nan)
        gs, fm = grid.grid_signal, grid.floor_mask
        zone_map[fm & (gs >= SIGNAL_GOOD_THRESHOLD)] = 3
        zone_map[fm & (gs < SIGNAL_GOOD_THRESHOLD) & (gs >= SIGNAL_WEAK_THRESHOLD)] = 2
        zone_map[fm & (gs < SIGNAL_WEAK_THRESHOLD) & (gs >= SIGNAL_DEAD_THRESHOLD)] = 1
        zone_map[fm & (gs < SIGNAL_DEAD_THRESHOLD)] = 0
        zone_masked = np.ma.masked_where(~fm, zone_map)

        fig, (ax_map, ax_pie) = plt.subplots(
            1, 2, figsize=(16, 9), gridspec_kw={"width_ratios": [3, 1]}
        )

        cmap_zones = ListedColormap(["#d32f2f", "#ff9800", "#fdd835", "#4caf50"])
        ax_map.imshow(
            zone_masked,
            origin="upper",
            cmap=cmap_zones,
            vmin=0,
            vmax=3,
            interpolation="nearest",
            extent=grid.extent,
        )
        self._draw_walls(ax_map, grid)
        self._draw_room_labels(ax_map, result.segment_map.segments)

        ax_map.set_title(
            f"Coverage Zones - {result.label}", fontsize=12, fontweight="bold"
        )
        ax_map.set_xlabel("X (pixels)")
        ax_map.set_ylabel("Y (pixels)")
        ax_map.set_aspect("equal")

        # Pie chart of area percentages
        sizes = [
            coverage["good"]["pct"],
            coverage["moderate"]["pct"],
            coverage["weak"]["pct"],
            coverage["dead"]["pct"],
        ]
        labels_pie = [
            f"Good\n(>{SIGNAL_GOOD_THRESHOLD:.0f}dBm)\n{sizes[0]:.1f}%",
            f"Moderate\n({SIGNAL_WEAK_THRESHOLD:.0f}~{SIGNAL_GOOD_THRESHOLD:.0f})\n{sizes[1]:.1f}%",
            f"Weak\n({SIGNAL_DEAD_THRESHOLD:.0f}~{SIGNAL_WEAK_THRESHOLD:.0f})\n{sizes[2]:.1f}%",
            f"Dead\n(<{SIGNAL_DEAD_THRESHOLD:.0f}dBm)\n{sizes[3]:.1f}%",
        ]
        colors_pie = ["#4caf50", "#fdd835", "#ff9800", "#d32f2f"]
        nonzero = [s > 0.1 for s in sizes]
        ax_pie.pie(
            [s for s, nz in zip(sizes, nonzero) if nz],
            labels=[label for label, nz in zip(labels_pie, nonzero) if nz],
            colors=[color for color, nz in zip(colors_pie, nonzero) if nz],
            autopct="",
            startangle=90,
            textprops={"fontsize": 9},
        )
        ax_pie.set_title(
            f"Coverage: {coverage['coverage_good_pct']:.0f}% Good\n"
            f"{coverage['coverage_usable_pct']:.0f}% Usable",
            fontsize=11,
            fontweight="bold",
        )

        self._save(fig, output_path, f"  Coverage summary saved: {output_path}")


class ShadowVisualizer(BaseVisualizer):
    """Shadow map: actual signal minus theoretical free-space prediction.

    Red areas = more attenuation than expected (walls/obstacles).
    """

    name = "shadow"
    min_points = 4

    def __init__(self, ap_position: Optional[tuple[float, float]] = None) -> None:
        self.ap_position = ap_position

    def render(self, result, output_path: str) -> None:
        if not self._has_enough_points(result):
            return

        ap_position = self._resolve_ap_position(result)
        if ap_position is None:
            print(f"  ! No AP position found for shadow map ({result.label})")
            return

        pixel_size = result.pixel_size
        ap_px, ap_py = ap_position[0] / pixel_size, ap_position[1] / pixel_size

        grid = SignalGrid.from_result(result)
        tx_power = result.overall_stats.get("max", -30.0)

        # Compute theoretical signal at each floor pixel based on distance to AP
        grid_theoretical = np.full((grid.height, grid.width), np.nan)
        for iy in range(grid.height):
            for ix in range(grid.width):
                if not grid.floor_mask[iy, ix]:
                    continue
                px_world = ix + grid.x_min
                py_world = iy + grid.y_min
                dist_px = np.sqrt((px_world - ap_px) ** 2 + (py_world - ap_py) ** 2)
                dist_m = dist_px * pixel_size / 1000.0
                grid_theoretical[iy, ix] = PathLossModel.theoretical_at_distance(
                    dist_m, tx_power
                )

        # Shadow = actual - theoretical (negative = more loss than free-space)
        shadow = grid.grid_signal - grid_theoretical
        shadow_masked = np.ma.masked_where(~grid.floor_mask, shadow)

        fig, ax = plt.subplots(1, 1, figsize=(12, 10))
        max_abs = max(
            abs(np.nanmin(shadow[grid.floor_mask])),
            abs(np.nanmax(shadow[grid.floor_mask])),
            1.0,
        )
        norm = TwoSlopeNorm(vmin=-max_abs, vcenter=0, vmax=max_abs)

        im = ax.imshow(
            shadow_masked,
            origin="upper",
            cmap="RdBu",
            norm=norm,
            interpolation="bilinear",
            extent=grid.extent,
        )
        self._draw_walls(ax, grid, alpha=0.6)
        ax.plot(ap_px, ap_py, "r*", markersize=18, zorder=12, label="AP (est.)")
        self._draw_room_labels(ax, result.segment_map.segments)

        cbar = fig.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label("Shadow (dB): Blue = better than FSPL, Red = extra attenuation")
        ax.set_title(
            f"Shadow/Attenuation Map - {result.label}\n"
            f"(Actual signal minus free-space prediction)",
            fontsize=11,
            fontweight="bold",
        )
        ax.set_xlabel("X (pixels)")
        ax.set_ylabel("Y (pixels)")
        ax.legend(loc="upper right", fontsize=10)
        ax.set_aspect("equal")

        self._save(fig, output_path, f"  Shadow map saved: {output_path}")

    def _resolve_ap_position(self, result):
        """Use the configured AP position, else fall back to the charger location."""
        if self.ap_position is not None:
            return self.ap_position
        for entity in result.vmap.get("entities", []):
            if entity.get("type") == "charger_location":
                pts = entity["points"]
                if len(pts) >= 2:
                    return (float(pts[0]), float(pts[1]))
        return None


class PathLossVisualizer(BaseVisualizer):
    """Scatter of signal vs distance with a fitted log-distance path-loss model."""

    name = "pathloss"
    min_points = 5

    def __init__(self, ap_position: Optional[tuple[float, float]] = None) -> None:
        self.ap_position = ap_position

    def render(self, result, output_path: str) -> None:
        if not self._has_enough_points(result):
            return

        ap_position = self._resolve_ap_position(result)
        if ap_position is None:
            return

        distances = PathLossModel.compute_distances(
            result.raw_points, ap_position[0], ap_position[1], result.pixel_size
        )
        signals = np.array([p.signal for p in result.raw_points])

        pl_model = PathLossModel.fit(distances, signals)
        if pl_model is None:
            return

        fig, ax = plt.subplots(1, 1, figsize=(10, 7))
        ax.scatter(
            distances,
            signals,
            c=signals,
            cmap="RdYlGn",
            edgecolors="black",
            linewidths=0.5,
            s=40,
            zorder=5,
            label="Measurements",
        )

        d_range = np.linspace(0.5, max(distances) * 1.1, 100)
        log_d = np.log10(d_range)
        fitted_signal = (
            pl_model["intercept_dbm"] + (-10 * pl_model["exponent_n"]) * log_d
        )
        ax.plot(
            d_range,
            fitted_signal,
            "r-",
            linewidth=2,
            alpha=0.8,
            label=f"Fitted: n={pl_model['exponent_n']:.2f}, R2={pl_model['r_squared']:.3f}",
        )

        fspl_signal = [
            PathLossModel.theoretical_at_distance(d, result.overall_stats["max"])
            for d in d_range
        ]
        ax.plot(
            d_range,
            fspl_signal,
            "b--",
            linewidth=1.5,
            alpha=0.5,
            label=f"Free-space (n={FSPL_EXPONENT_FREESPACE})",
        )

        ax.set_xlabel("Distance from AP (meters)")
        ax.set_ylabel("Signal Strength (dBm)")
        ax.set_title(
            f"Path Loss Model - {result.label}\n"
            f"Fitted exponent n={pl_model['exponent_n']:.2f} "
            f"(free-space=2.0, typical indoor=2.5-4.0)",
            fontsize=11,
            fontweight="bold",
        )
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

        # Annotate path loss exponent interpretation
        n = pl_model["exponent_n"]
        if n < 2.5:
            env = "open/corridor"
        elif n < 3.5:
            env = "typical residential"
        elif n < 4.5:
            env = "dense walls/obstacles"
        else:
            env = "very obstructed"
        ax.annotate(
            f"Environment: {env}",
            xy=(0.02, 0.02),
            xycoords="axes fraction",
            fontsize=9,
            fontstyle="italic",
            color="gray",
        )

        self._save(fig, output_path, f"  Path loss plot saved: {output_path}")

    def _resolve_ap_position(self, result):
        if self.ap_position is not None:
            return self.ap_position
        for entity in result.vmap.get("entities", []):
            if entity.get("type") == "charger_location":
                pts = entity["points"]
                if len(pts) >= 2:
                    return (float(pts[0]), float(pts[1]))
        return None


class Surface3DVisualizer(BaseVisualizer):
    """3D surface plot with signal strength as height (WiFi 'landscape')."""

    name = "surface3d"
    min_points = 4

    def render(self, result, output_path: str) -> None:
        if not self._has_enough_points(result):
            return

        grid = SignalGrid.from_result(result)

        # Subsample for performance (3D plots are slow at full resolution)
        subsample = max(1, max(grid.width, grid.height) // 100)
        grid_sub = grid.grid_signal[::subsample, ::subsample]
        floor_sub = grid.floor_mask[::subsample, ::subsample]
        grid_sub_masked = np.where(floor_sub, grid_sub, np.nan)

        h_sub, w_sub = grid_sub_masked.shape
        X = np.linspace(grid.x_min, grid.x_max, w_sub)
        Y = np.linspace(grid.y_min, grid.y_max, h_sub)
        X_mesh, Y_mesh = np.meshgrid(X, Y)

        fig = plt.figure(figsize=(14, 10))
        ax = fig.add_subplot(111, projection="3d")
        surf = ax.plot_surface(
            X_mesh,
            Y_mesh,
            grid_sub_masked,
            cmap="RdYlGn",
            alpha=0.85,
            linewidth=0,
            antialiased=True,
            rstride=1,
            cstride=1,
        )

        ax.set_xlabel("X (pixels)")
        ax.set_ylabel("Y (pixels)")
        ax.set_zlabel("Signal (dBm)")
        ax.set_title(
            f"WiFi Signal Landscape - {result.label}", fontsize=12, fontweight="bold"
        )
        fig.colorbar(surf, ax=ax, shrink=0.6, pad=0.1, label="Signal (dBm)")
        ax.view_init(elev=35, azim=-60)  # Good viewing perspective

        self._save(fig, output_path, f"  3D surface saved: {output_path}")
