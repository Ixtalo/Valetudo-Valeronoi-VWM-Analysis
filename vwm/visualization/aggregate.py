# vwm/visualization/aggregate.py
"""Aggregate multi-scan visualizations: spatial grid, room matrix, temporal summary.

These answer the core questions:
  - *When* was WiFi good or bad?      →  RoomMatrixVisualizer, TemporalSummaryVisualizer
  - *Where* was WiFi good or bad?     →  SpatialGridVisualizer
  - *How did it evolve over time?*    →  all three + DifferenceVisualizer
"""

from __future__ import annotations

import math
from datetime import datetime
from typing import Optional

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from loguru import logger
from matplotlib.colors import Normalize

from ..config import SIGNAL_GOOD_THRESHOLD, SIGNAL_WEAK_THRESHOLD
from ..grid import SignalGrid
from .base import BaseVisualizer


def _parse_label_dt(label: str) -> Optional[datetime]:
    """Try to parse a scan label string as a datetime object."""
    for fmt in ("%Y-%m-%d_%H%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d_%H%M%S"):
        try:
            return datetime.strptime(label, fmt)
        except ValueError:
            continue
    return None


class SpatialGridVisualizer(BaseVisualizer):
    """Mosaic of heatmaps for all significant scans in chronological order.

    Answers: *where* was WiFi good or bad, across all measurement runs.
    Subsamples evenly to MAX_GRID panels when there are many scans.
    """

    name = "spatial_grid"
    MAX_GRID = 24

    def render(self, results: list, output_path: str) -> None:
        if not results:
            return

        display = results
        if len(results) > self.MAX_GRID:
            step = len(results) / self.MAX_GRID
            display = [results[int(i * step)] for i in range(self.MAX_GRID)]
            logger.info(
                f"SpatialGrid: showing {len(display)}/{len(results)} scans (subsampled)"
            )

        n = len(display)
        cols = min(4, n)
        rows = math.ceil(n / cols)

        all_signals = [p.signal for r in display for p in r.raw_points]
        if not all_signals:
            return
        norm = Normalize(vmin=min(all_signals) - 3, vmax=max(all_signals) + 3)

        fig, axes = plt.subplots(
            rows, cols, figsize=(cols * 4, rows * 3.5), squeeze=False
        )
        axes_flat = axes.flatten()

        for i, res in enumerate(display):
            ax = axes_flat[i]
            try:
                grid = SignalGrid.from_result(res)
                masked = np.ma.masked_where(~grid.floor_mask, grid.grid_signal)
                ax.imshow(
                    masked,
                    origin="upper",
                    cmap="RdYlGn",
                    norm=norm,
                    interpolation="bilinear",
                    extent=grid.extent,
                )
                self._draw_walls(ax, grid, alpha=0.5)
            except Exception as exc:
                logger.warning(f"SpatialGrid: cannot render {res.label}: {exc}")
                ax.text(
                    0.5,
                    0.5,
                    "n/a",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                    fontsize=9,
                    color="red",
                )
            ax.set_title(res.label, fontsize=7, pad=2)
            ax.axis("off")

        for ax in axes_flat[n:]:
            ax.set_visible(False)

        sm = plt.cm.ScalarMappable(cmap="RdYlGn", norm=norm)
        sm.set_array([])
        fig.colorbar(sm, ax=list(axes_flat[:n]), shrink=0.5, label="Signal (dBm)")

        suffix = (
            f" [{len(display)}/{len(results)} shown]"
            if len(results) > self.MAX_GRID
            else ""
        )
        fig.suptitle(
            f"WiFi Signal – Spatial Overview{suffix}", fontsize=12, fontweight="bold"
        )
        self._save(fig, output_path)


class RoomMatrixVisualizer(BaseVisualizer):
    """Signal heatmap matrix: rooms (Y) × scans/time (X), colour = median dBm.

    Directly answers *when* and *where* WiFi was good or bad.
    """

    name = "room_matrix"

    def render(self, results: list, output_path: str) -> None:
        if len(results) < 2:
            return

        all_rooms: dict[str, str] = {
            sid: st["name"]
            for r in results
            for sid, st in r.room_stats.items()
            if sid != "_unassigned"
        }
        if not all_rooms:
            logger.debug("RoomMatrix: no room assignments, skipping")
            return

        room_ids = sorted(all_rooms.keys())

        # Build matrix [rooms × scans]
        matrix = np.full((len(room_ids), len(results)), np.nan)
        for j, res in enumerate(results):
            for i, seg_id in enumerate(room_ids):
                if seg_id in res.room_stats:
                    matrix[i, j] = res.room_stats[seg_id]["median"]

        fig_w = max(8, min(len(results) * 0.4, 44))
        fig_h = max(3, len(room_ids) * 0.65 + 2)
        fig, ax = plt.subplots(figsize=(fig_w, fig_h))

        vmin, vmax = np.nanmin(matrix) - 2, np.nanmax(matrix) + 2
        im = ax.imshow(
            matrix,
            aspect="auto",
            cmap="RdYlGn",
            vmin=vmin,
            vmax=vmax,
            interpolation="nearest",
        )

        ax.set_yticks(range(len(room_ids)))
        ax.set_yticklabels([all_rooms[s] for s in room_ids], fontsize=9)
        ax.set_xticks(range(len(results)))
        ax.set_xticklabels(
            [r.label for r in results], rotation=45, ha="right", fontsize=7
        )

        # Annotate each cell with the signal value
        for i in range(len(room_ids)):
            for j in range(len(results)):
                v = matrix[i, j]
                if not np.isnan(v):
                    tc = "white" if v < SIGNAL_WEAK_THRESHOLD or v > -45 else "black"
                    ax.text(
                        j, i, f"{v:.0f}", ha="center", va="center", fontsize=6, color=tc
                    )

        fig.colorbar(im, ax=ax, label="Median Signal (dBm)", shrink=0.8)
        ax.set_title(
            "WiFi Signal per Room over Time  (median dBm)\n"
            "Green = good  |  Red = weak / dead",
            fontweight="bold",
        )
        ax.set_xlabel("Scan (chronological →)")
        ax.set_ylabel("Room")
        self._save(fig, output_path)


class TemporalSummaryVisualizer(BaseVisualizer):
    """Two-panel time-series: overall signal band + per-room medians.

    Uses a proper datetime axis when labels contain parseable dates.
    Handles hundreds of scans gracefully (auto-decimates x-axis ticks).
    """

    name = "temporal_signal"

    def render(self, results: list, output_path: str) -> None:
        if len(results) < 2:
            return

        dts = [_parse_label_dt(r.label) for r in results]
        use_dt = all(d is not None for d in dts)
        x_vals = dts if use_dt else list(range(len(results)))

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

        means = [r.overall_stats.get("mean", np.nan) for r in results]
        mins = [r.overall_stats.get("min", np.nan) for r in results]
        maxs = [r.overall_stats.get("max", np.nan) for r in results]

        ax1.plot(x_vals, means, "b-o", linewidth=1.5, markersize=3, label="Mean")
        ax1.fill_between(x_vals, mins, maxs, alpha=0.15, color="blue", label="Min–Max")
        ax1.axhline(
            SIGNAL_GOOD_THRESHOLD,
            color="green",
            linestyle="--",
            linewidth=0.8,
            alpha=0.6,
            label=f"Good ({SIGNAL_GOOD_THRESHOLD:.0f} dBm)",
        )
        ax1.set_ylabel("Signal (dBm)")
        ax1.set_title("Overall Signal over Time", fontweight="bold")
        ax1.legend(fontsize=8)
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
            ax2.plot(
                x_vals,
                ys,
                "-o",
                color=colors[idx],
                linewidth=1.2,
                markersize=2,
                label=name,
            )
        ax2.axhline(
            SIGNAL_GOOD_THRESHOLD,
            color="green",
            linestyle="--",
            linewidth=0.8,
            alpha=0.5,
        )
        ax2.set_ylabel("Signal (dBm)")
        ax2.set_title("Signal per Room over Time  (median dBm)", fontweight="bold")
        ax2.legend(loc="lower left", fontsize=8, ncol=2)
        ax2.grid(True, alpha=0.3)

        if use_dt:
            ax2.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
            ax2.xaxis.set_major_locator(mdates.AutoDateLocator())
            fig.autofmt_xdate(rotation=30)
        else:
            n = len(results)
            step = max(1, n // 20)
            ax2.set_xticks(x_vals[::step])
            ax2.set_xticklabels(
                [results[i].label for i in range(0, n, step)],
                rotation=30,
                ha="right",
                fontsize=7,
            )

        self._save(fig, output_path)
