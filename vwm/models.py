"""Core data types shared across the analysis pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple, Optional

from .geometry import SegmentMap
from .transform import CoordinateTransform


class MeasPoint(NamedTuple):
    """A single WiFi measurement point with position, signal, and room assignment.

    Using NamedTuple for clarity: access via p.x, p.signal, p.room
    instead of cryptic p[0], p[2], p[3].
    """

    x: float  # Raw measurement X coordinate (before transform)
    y: float  # Raw measurement Y coordinate (before transform)
    signal: float  # Mean signal strength in dBm
    room: str  # Assigned room name ("" or "(unassigned)" if no match)


@dataclass
class AnalysisResult:
    """Full result of analyzing one .vwm document (replaces the old result dict)."""

    label: str
    segment_map: SegmentMap
    room_stats: dict
    overall_stats: dict
    best_point: Optional[MeasPoint]
    worst_point: Optional[MeasPoint]
    raw_points: list[MeasPoint]
    vmap: dict
    transform: CoordinateTransform
    pixel_size: int
    filter_info: dict
    adjacencies: list[tuple[str, str]] = field(default_factory=list)
