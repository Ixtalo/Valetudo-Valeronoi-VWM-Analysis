"""Geometry helpers: RLE pixel decoding, segment maps and spatial queries."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Optional


class PixelUtils:
    """Stateless helpers for pixel-set operations."""

    @staticmethod
    def decode_compressed_pixels(compressed: list[int]) -> set[tuple[int, int]]:
        """Decode RLE-compressed pixel array into a set of (x, y) coordinates.

        Input format: flat array of triplets [x, y, run_length, ...]
        Each triplet means: starting at (x, y), fill run_length pixels in +x direction.

        Example: [10, 5, 3] -> {(10,5), (11,5), (12,5)}
        """
        if not compressed:
            return set()

        pixels = set()
        for i in range(0, len(compressed) - 2, 3):
            x, y, length = compressed[i], compressed[i + 1], compressed[i + 2]
            for dx in range(length):
                pixels.add((x + dx, y))
        return pixels

    @staticmethod
    def dilate(pixels: set[tuple[int, int]], radius: int) -> set[tuple[int, int]]:
        """Expand a pixel set by adding all neighbors within +/-radius.

        Used to pre-compute a "fuzzy" version of segment pixels so that
        hit-counting during transform detection does not need a nested loop
        for each measurement point.
        """
        dilated = set()
        for px, py in pixels:
            for dx in range(-radius, radius + 1):
                for dy in range(-radius, radius + 1):
                    dilated.add((px + dx, py + dy))
        return dilated


@dataclass
class SegmentMap:
    """Parsed map layers: room segments plus wall pixels.

    ``segments`` maps segmentId -> {name, pixels, area, dimensions} to keep the
    data JSON-shaped, while behaviour (lookup, adjacency) lives in this class.
    """

    segments: dict[str, dict]
    walls: set[tuple[int, int]]

    @classmethod
    def from_layers(cls, layers: list[dict]) -> "SegmentMap":
        """Parse ALL map layers in a single pass, extracting segments and walls."""
        segments: dict[str, dict] = {}
        walls: set[tuple[int, int]] = set()

        for layer in layers:
            ltype = layer.get("type")
            pixels = PixelUtils.decode_compressed_pixels(
                layer.get("compressedPixels", [])
            )

            if ltype == "segment":
                meta = layer.get("metaData", {})
                seg_id = meta.get("segmentId", "unknown")
                segments[seg_id] = {
                    "name": meta.get("name", f"Segment {seg_id}"),
                    "pixels": pixels,
                    "area": meta.get("area", 0),
                    "dimensions": layer.get("dimensions", {}),
                }
            elif ltype == "wall":
                walls |= pixels

        return cls(segments=segments, walls=walls)

    @cached_property
    def all_pixels(self) -> set[tuple[int, int]]:
        """Union of all segment pixels (floor area)."""
        pixels: set[tuple[int, int]] = set()
        for seg in self.segments.values():
            pixels |= seg["pixels"]
        return pixels

    @cached_property
    def pixel_to_segment(self) -> dict[tuple[int, int], str]:
        """Flat lookup: pixel coordinate -> segment_id (enables O(1) assignment)."""
        px_map: dict[tuple[int, int], str] = {}
        for seg_id, seg in self.segments.items():
            for px in seg["pixels"]:
                px_map[px] = seg_id
        return px_map

    def find_segment_for_point(
        self, px: float, py: float, tolerance: int = 5
    ) -> Optional[str]:
        """Find which segment a transformed pixel coordinate belongs to.

        Two-level strategy:
          1. O(1) exact lookup in the pixel->segment map
          2. Spiral search outward (up to +/-tolerance) for edge cases
        """
        ipx, ipy = int(round(px)), int(round(py))

        # Level 1: exact O(1) lookup
        seg_id = self.pixel_to_segment.get((ipx, ipy))
        if seg_id:
            return seg_id

        # Level 2: spiral outward for near-miss assignment
        for r in range(1, tolerance + 1):
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    if abs(dx) == r or abs(dy) == r:
                        seg_id = self.pixel_to_segment.get((ipx + dx, ipy + dy))
                        if seg_id:
                            return seg_id
        return None

    def find_adjacent_segments(self, tolerance: int = 3) -> list[tuple[str, str]]:
        """Find pairs of segments that share a boundary (within tolerance pixels).

        Used for wall attenuation analysis: adjacent rooms likely have a wall
        between them. Returns list of (seg_id_a, seg_id_b) pairs.
        """
        seg_ids = list(self.segments.keys())
        adjacencies: list[tuple[str, str]] = []

        for i in range(len(seg_ids)):
            # Dilate segment A's pixels by tolerance
            pixels_a = self.segments[seg_ids[i]]["pixels"]
            dilated_a = PixelUtils.dilate(pixels_a, radius=tolerance)

            for j in range(i + 1, len(seg_ids)):
                pixels_b = self.segments[seg_ids[j]]["pixels"]
                # If dilated A overlaps with B, they are adjacent
                if dilated_a & pixels_b:
                    adjacencies.append((seg_ids[i], seg_ids[j]))

        return adjacencies
