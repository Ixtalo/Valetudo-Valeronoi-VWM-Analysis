# vwm/analyzer.py
"""End-to-end analysis of a single .vwm document."""

from __future__ import annotations

import numpy as np
from loguru import logger

from .config import HIT_TOLERANCE_RADIUS
from .filtering import OutlierFilter
from .geometry import PixelUtils, SegmentMap
from .models import AnalysisResult, MeasPoint
from .transform import TransformDetector


class DocumentAnalyzer:
    """Analyze one .vwm document end-to-end and return an AnalysisResult."""

    def __init__(self) -> None:
        self._detector = TransformDetector()
        self._filter = OutlierFilter()

    def analyze(self, doc: dict, label: str) -> AnalysisResult:
        vmap = doc["map"]
        measurements = doc.get("measurements", [])
        pixel_size = vmap.get("pixelSize", 5)

        segment_map = SegmentMap.from_layers(vmap.get("layers", []))
        all_pixels = segment_map.all_pixels
        dilated_pixels = PixelUtils.dilate(all_pixels, radius=HIT_TOLERANCE_RADIUS)

        transform = self._detector.detect(
            measurements, all_pixels, dilated_pixels, pixel_size
        )

        raw_points: list[MeasPoint] = []
        for m in measurements:
            signals = m.get("data", [])
            if not signals:
                continue
            raw_points.append(
                MeasPoint(x=m["x"], y=m["y"], signal=float(np.mean(signals)), room="")
            )

        raw_points, filter_info = self._filter.filter(raw_points)
        self._log_filtering(filter_info)

        pixel_coords = transform.apply_batch(raw_points)
        measurements_by_room: dict[str, list[float]] = {
            sid: [] for sid in segment_map.segments
        }
        measurements_by_room["_unassigned"] = []

        assigned_points: list[MeasPoint] = []
        for i, point in enumerate(raw_points):
            px, py = pixel_coords[i]
            seg_id = segment_map.find_segment_for_point(px, py)
            if seg_id:
                measurements_by_room[seg_id].append(point.signal)
                room_name = segment_map.segments[seg_id]["name"]
            else:
                measurements_by_room["_unassigned"].append(point.signal)
                room_name = "(unassigned)"
            assigned_points.append(point._replace(room=room_name))

        all_signals = [p.signal for p in assigned_points]
        overall_stats = self._compute_stats(all_signals) if all_signals else {}

        room_stats = {}
        for seg_id, signals in measurements_by_room.items():
            if not signals:
                continue
            name = (
                segment_map.segments[seg_id]["name"]
                if seg_id in segment_map.segments
                else "(unassigned)"
            )
            room_stats[seg_id] = {"name": name, **self._compute_stats(signals)}

        return AnalysisResult(
            label=label,
            segment_map=segment_map,
            room_stats=room_stats,
            overall_stats=overall_stats,
            best_point=max(assigned_points, key=lambda p: p.signal)
            if assigned_points
            else None,
            worst_point=min(assigned_points, key=lambda p: p.signal)
            if assigned_points
            else None,
            raw_points=assigned_points,
            vmap=vmap,
            transform=transform,
            pixel_size=pixel_size,
            filter_info=filter_info,
            adjacencies=segment_map.find_adjacent_segments(),
        )

    @staticmethod
    def _log_filtering(filter_info: dict) -> None:
        if filter_info.get("spatial_removed", 0) > 0:
            logger.debug(f"Spatial outliers removed: {filter_info['spatial_removed']}")
        if filter_info.get("signal_removed", 0) > 0:
            fences = filter_info.get("signal_fences", (0, 0))
            logger.debug(
                f"Signal outliers removed: {filter_info['signal_removed']} "
                f"(fences: {fences[0]:.1f}/{fences[1]:.1f} dBm)"
            )

    @staticmethod
    def _compute_stats(values: list[float]) -> dict:
        arr = np.array(values)
        return {
            "count": len(arr),
            "mean": float(np.mean(arr)),
            "median": float(np.median(arr)),
            "std": float(np.std(arr)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "p10": float(np.percentile(arr, 10)),
            "p90": float(np.percentile(arr, 90)),
        }
