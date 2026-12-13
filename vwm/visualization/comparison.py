"""Cross-scan visualizations: difference maps, time series and animations."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from loguru import logger
from matplotlib.colors import Normalize, TwoSlopeNorm

from ..grid import SignalGrid
from .base import BaseVisualizer


class DifferenceVisualizer(BaseVisualizer):
    """Difference heatmap: signal change between two scans.

    Blue = improved (B > A), Red = degraded (B < A).
    """

    name = "difference"

    def render(self, result_a, result_b, output_path: str) -> None:
        if not result_a.raw_points or not result_b.raw_points:
            return

        xa0, xa1, ya0, ya1 = SignalGrid.compute_bounds(result_a)
        xb0, xb1, yb0, yb1 = SignalGrid.compute_bounds(result_b)
        x_min, x_max = min(xa0, xb0), max(xa1, xb1)
        y_min, y_max = min(ya0, yb0), max(ya1, yb1)
        width, height = x_max - x_min + 1, y_max - y_min + 1

        floor_a, _ = SignalGrid.build_masks(
            result_a.segment_map, x_min, y_min, width, height
        )
        floor_b, wall_mask = SignalGrid.build_masks(
            result_b.segment_map, x_min, y_min, width, height
        )
        floor_mask = floor_a | floor_b

        grid_a, _ = SignalGrid.interpolate(
            result_a.raw_points, result_a.transform, x_min, y_min, width, height
        )
        grid_b, _ = SignalGrid.interpolate(
            result_b.raw_points, result_b.transform, x_min, y_min, width, height
        )

        diff = grid_b - grid_a
        diff_masked = np.ma.masked_where(~floor_mask, diff)
        extent = [x_min, x_max, y_max, y_min]

        fig, ax = plt.subplots(figsize=(12, 10))
        max_abs = max(
            abs(np.nanmin(diff[floor_mask])), abs(np.nanmax(diff[floor_mask])), 1.0
        )
        norm = TwoSlopeNorm(vmin=-max_abs, vcenter=0, vmax=max_abs)

        im = ax.imshow(
            diff_masked,
            origin="upper",
            cmap="RdBu",
            norm=norm,
            interpolation="bilinear",
            extent=extent,
        )

        wall_display = np.ma.masked_where(~wall_mask, np.ones((height, width)))
        ax.imshow(wall_display, origin="upper", cmap="gray_r", alpha=0.6, extent=extent)

        for seg in result_b.segment_map.segments.values():
            dims = seg["dimensions"]
            if dims and "x" in dims and "y" in dims:
                ax.text(
                    dims["x"]["mid"],
                    dims["y"]["mid"],
                    seg["name"],
                    ha="center",
                    va="center",
                    fontsize=8,
                    fontweight="bold",
                    color="white",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.6),
                    zorder=10,
                )

        cbar = fig.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label("Signal Change (dBm): Blue = Improved, Red = Degraded")
        ax.set_title(
            f"Signal Difference: {result_b.label} vs {result_a.label}\n"
            "(Positive = improvement)",
            fontsize=12,
            fontweight="bold",
        )
        ax.set_xlabel("X (pixels)")
        ax.set_ylabel("Y (pixels)")
        ax.set_aspect("equal")
        self._save(fig, output_path)


class TimeSeriesVisualizer(BaseVisualizer):
    """Two-panel line chart (kept for API compatibility; see TemporalSummaryVisualizer)."""

    name = "signal_over_time"

    def render(self, results: list, output_path: str) -> None:
        if len(results) < 2:
            return

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        x_pos = range(len(results))
        labels = [r.label for r in results]

        overall_means = [r.overall_stats.get("mean", np.nan) for r in results]
        overall_min = [r.overall_stats.get("min", np.nan) for r in results]
        overall_max = [r.overall_stats.get("max", np.nan) for r in results]

        ax1.plot(x_pos, overall_means, "b-o", linewidth=2, label="Mean")
        ax1.fill_between(
            x_pos,
            overall_min,
            overall_max,
            alpha=0.15,
            color="blue",
            label="Min-Max range",
        )
        ax1.set_ylabel("Signal (dBm)")
        ax1.set_title("Overall Signal Over Time", fontweight="bold")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        all_rooms = {
            sid: st["name"]
            for r in results
            for sid, st in r.room_stats.items()
            if sid != "_unassigned"
        }
        colors = plt.cm.tab10(np.linspace(0, 1, max(len(all_rooms), 1)))
        for idx, (seg_id, name) in enumerate(sorted(all_rooms.items())):
            ys = [
                r.room_stats[seg_id]["median"] if seg_id in r.room_stats else np.nan
                for r in results
            ]
            ax2.plot(x_pos, ys, "-o", color=colors[idx], linewidth=1.5, label=name)

        ax2.set_ylabel("Signal (dBm)")
        ax2.set_xlabel("Timestamp")
        ax2.set_title("Signal Per Room Over Time", fontweight="bold")
        ax2.set_xticks(list(x_pos))
        ax2.set_xticklabels(labels, rotation=30, ha="right")
        ax2.legend(loc="lower left", fontsize=8, ncol=2)
        ax2.grid(True, alpha=0.3)
        self._save(fig, output_path)


class AnimationVisualizer(BaseVisualizer):
    """Animated GIF cycling through heatmaps of all significant scans."""

    name = "signal_animation"

    def render(self, results: list, output_path: str) -> None:
        if len(results) < 2:
            return

        try:
            from PIL import Image
        except ImportError:
            logger.warning(
                "Pillow not installed – skipping GIF. Run: pip install Pillow"
            )
            return

        all_signals = [p.signal for res in results for p in res.raw_points]
        if not all_signals:
            return
        norm = Normalize(vmin=min(all_signals) - 5, vmax=max(all_signals) + 5)

        frames = []
        for res in results:
            if not res.raw_points or len(res.raw_points) < 2:
                continue
            try:
                grid = SignalGrid.from_result(res)
            except (ValueError, IndexError):
                continue

            masked = np.ma.masked_where(~grid.floor_mask, grid.grid_signal)
            fig, ax = plt.subplots(figsize=(10, 8))
            ax.imshow(
                masked,
                origin="upper",
                cmap="RdYlGn",
                norm=norm,
                interpolation="bilinear",
                extent=grid.extent,
            )
            self._draw_walls(ax, grid)
            ax.set_title(
                f"{res.label} ({len(res.raw_points)} pts)",
                fontsize=14,
                fontweight="bold",
            )
            ax.set_aspect("equal")
            ax.axis("off")

            fig.canvas.draw()
            buf = fig.canvas.buffer_rgba()
            frames.append(Image.fromarray(np.asarray(buf)[:, :, :3]))
            plt.close(fig)

        if len(frames) >= 2:
            frames[0].save(
                output_path,
                save_all=True,
                append_images=frames[1:],
                duration=800,
                loop=0,
            )
