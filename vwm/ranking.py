"""Room ranking, pass/fail assessment and wall attenuation estimation."""

from __future__ import annotations

from .signal_models import BandwidthEstimator, SignalGrade


class RoomRanker:
    """Rank rooms by signal quality, weighted by room area."""

    def rank(self, result) -> list[dict]:
        """Return rooms sorted best-first.

        Scoring: score = median_signal + 0.1 * (area_fraction * 100)
        This slightly favors larger rooms (they matter more for overall coverage).
        """
        segments = result.segment_map.segments
        room_stats = result.room_stats

        total_area = sum(seg.get("area", 0) for seg in segments.values()) or 1

        ranking = []
        for seg_id, stats in room_stats.items():
            if seg_id == "_unassigned":
                continue
            area = segments.get(seg_id, {}).get("area", 0)
            area_fraction = area / total_area
            median_signal = stats["median"]
            score = median_signal + 0.1 * (area_fraction * 100)

            ranking.append(
                {
                    "seg_id": seg_id,
                    "name": stats["name"],
                    "median_signal": median_signal,
                    "mean_signal": stats["mean"],
                    "area_m2": area / 10000.0,  # cm^2 -> m^2
                    "area_fraction": area_fraction,
                    "score": score,
                    "est_bandwidth_mbps": BandwidthEstimator.estimate(median_signal),
                    "grade": SignalGrade.letter(median_signal),
                }
            )

        return sorted(ranking, key=lambda x: x["score"], reverse=True)


class PassFailAssessor:
    """Evaluate each room against a signal quality threshold."""

    def assess(self, result, threshold: float) -> list[dict]:
        """A room 'passes' if its median signal is above the threshold."""
        assessments = []
        for seg_id, stats in result.room_stats.items():
            if seg_id == "_unassigned":
                continue
            median = stats["median"]
            assessments.append(
                {
                    "name": stats["name"],
                    "median_signal": median,
                    "threshold": threshold,
                    "margin_db": median - threshold,
                    "status": "PASS" if median >= threshold else "FAIL",
                }
            )
        return sorted(assessments, key=lambda x: x["margin_db"])


class WallAttenuationEstimator:
    """Estimate signal attenuation across walls between adjacent rooms."""

    def estimate(self, result, adjacencies: list[tuple[str, str]]) -> list[dict]:
        """Compare mean signal on each side of adjacent rooms.

        A large difference suggests significant wall attenuation. This is an
        approximation - it doesn't account for distance to AP.
        """
        room_stats = result.room_stats
        segments = result.segment_map.segments
        attenuations = []

        for seg_a, seg_b in adjacencies:
            if seg_a not in room_stats or seg_b not in room_stats:
                continue
            mean_a = room_stats[seg_a]["mean"]
            mean_b = room_stats[seg_b]["mean"]
            name_a = segments[seg_a]["name"]
            name_b = segments[seg_b]["name"]

            attenuations.append(
                {
                    "room_a": name_a,
                    "room_b": name_b,
                    "signal_a": mean_a,
                    "signal_b": mean_b,
                    "delta_db": abs(mean_a - mean_b),
                    "stronger_side": name_a if mean_a > mean_b else name_b,
                    "weaker_side": name_b if mean_a > mean_b else name_a,
                }
            )

        # Sort by attenuation (highest first - most impactful walls)
        return sorted(attenuations, key=lambda x: x["delta_db"], reverse=True)
