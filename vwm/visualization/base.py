"""Shared visualization base class with common drawing helpers."""

from __future__ import annotations

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np


class BaseVisualizer:
    """Base class for all visualizers.

    Provides shared helpers (walls, room labels, saving) so each concrete
    visualizer only implements its specific rendering logic in ``render``.
    """

    #: Filename prefix used by the CLI when composing output paths.
    name: str = "plot"
    #: Minimum number of measurement points required to render.
    min_points: int = 1

    def render(self, result, output_path: str) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    # ─── Guards ─────────────────────────────────────────────────────────────────

    def _has_enough_points(self, result) -> bool:
        return bool(result.raw_points) and len(result.raw_points) >= self.min_points

    # ─── Drawing helpers ─────────────────────────────────────────────────────────

    @staticmethod
    def _disk_kernel(radius: int) -> np.ndarray:
        """Create a circular boolean structuring element (disk kernel)."""
        yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
        return (xx**2 + yy**2) <= radius**2

    def _draw_walls(self, ax, grid, alpha: float = 0.8) -> None:
        """Overlay wall pixels as a semi-transparent dark mask."""
        wall_display = np.ma.masked_where(
            ~grid.wall_mask, np.ones((grid.height, grid.width))
        )
        ax.imshow(
            wall_display, origin="upper", cmap="gray_r", alpha=alpha, extent=grid.extent
        )

    def _draw_room_labels(self, ax, segments, extra: Optional[dict] = None) -> None:
        """Draw centered room name labels (optionally with extra suffix text)."""
        for seg_id, seg in segments.items():
            dims = seg["dimensions"]
            if dims and "x" in dims and "y" in dims:
                label = seg["name"]
                if extra and seg_id in extra:
                    label += extra[seg_id]
                ax.text(
                    dims["x"]["mid"],
                    dims["y"]["mid"],
                    label,
                    ha="center",
                    va="center",
                    fontsize=8,
                    fontweight="bold",
                    color="white",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.6),
                    zorder=10,
                )

    def _save(self, fig, output_path: str, message: str = "") -> None:
        """Finalize layout, save the figure and close it.

        The ``message`` parameter is kept for API compatibility but no longer
        printed – the CLI prints a single summary line instead of per-file messages.
        """
        fig.tight_layout()
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
