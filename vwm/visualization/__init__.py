# vwm/visualization/__init__.py
"""Visualization classes for WiFi signal analysis."""

from .aggregate import (
    RoomMatrixVisualizer,
    SpatialGridVisualizer,
    TemporalSummaryVisualizer,
)
from .base import BaseVisualizer
from .comparison import AnimationVisualizer, DifferenceVisualizer, TimeSeriesVisualizer
from .spatial import (
    BandwidthVisualizer,
    CoverageSummaryVisualizer,
    DeadZoneVisualizer,
    GradientVisualizer,
    HeatmapVisualizer,
    IsoLineVisualizer,
    PathLossVisualizer,
    ShadowVisualizer,
    Surface3DVisualizer,
)

__all__ = [
    "BaseVisualizer",
    # aggregate (default output)
    "SpatialGridVisualizer",
    "RoomMatrixVisualizer",
    "TemporalSummaryVisualizer",
    # comparison
    "TimeSeriesVisualizer",
    "DifferenceVisualizer",
    "AnimationVisualizer",
    # spatial (per-scan detail)
    "HeatmapVisualizer",
    "IsoLineVisualizer",
    "GradientVisualizer",
    "DeadZoneVisualizer",
    "BandwidthVisualizer",
    "CoverageSummaryVisualizer",
    "ShadowVisualizer",
    "PathLossVisualizer",
    "Surface3DVisualizer",
]
