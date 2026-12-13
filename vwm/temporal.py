"""Temporal analysis across multiple scan runs."""

from __future__ import annotations

import numpy as np
from scipy.stats import linregress


class TemporalAnalyzer:
    """Detect drift, stability and anomalies across a list of AnalysisResult."""

    @staticmethod
    def _trend(slope: float) -> str:
        return "degrading" if slope < -0.5 else "improving" if slope > 0.5 else "stable"

    def drift_analysis(self, results: list) -> dict:
        """Detect signal trends over time using linear regression.

        For each room and for overall signal, fits a line through the time-series
        of mean values. A significant slope indicates drift.
        """
        if len(results) < 3:
            return {"note": "Need >=3 scans for drift analysis"}

        x = np.arange(len(results), dtype=float)
        drift: dict = {}

        # Overall trend
        overall_means = [r.overall_stats.get("mean", np.nan) for r in results]
        valid = ~np.isnan(overall_means)
        if np.sum(valid) >= 3:
            slope, _, r_val, p_val, _ = linregress(
                x[valid], np.array(overall_means)[valid]
            )
            drift["overall"] = {
                "slope_db_per_scan": float(slope),
                "r_squared": float(r_val**2),
                "p_value": float(p_val),
                "trend": self._trend(slope),
            }

        # Collect all rooms seen across scans
        all_rooms: dict[str, str] = {}
        for res in results:
            for seg_id, stats in res.room_stats.items():
                if seg_id != "_unassigned":
                    all_rooms.setdefault(seg_id, stats["name"])

        drift["rooms"] = {}
        for seg_id, name in all_rooms.items():
            means = np.array(
                [
                    res.room_stats[seg_id]["mean"]
                    if seg_id in res.room_stats
                    else np.nan
                    for res in results
                ]
            )
            valid = ~np.isnan(means)
            if np.sum(valid) >= 3:
                slope, _, r_val, p_val, _ = linregress(x[valid], means[valid])
                drift["rooms"][seg_id] = {
                    "name": name,
                    "slope_db_per_scan": float(slope),
                    "r_squared": float(r_val**2),
                    "p_value": float(p_val),
                    "trend": self._trend(slope),
                }

        return drift

    def stability_scores(self, results: list) -> dict:
        """Compute signal stability (temporal consistency) per room.

        Stability = inverse of standard deviation over time.
        """
        if len(results) < 2:
            return {}

        all_rooms: dict[str, dict] = {}
        for res in results:
            for seg_id, stats in res.room_stats.items():
                if seg_id != "_unassigned":
                    all_rooms.setdefault(seg_id, {"name": stats["name"], "values": []})
                    all_rooms[seg_id]["values"].append(stats["mean"])

        stability = {}
        for seg_id, info in all_rooms.items():
            values = np.array(info["values"])
            if len(values) < 2:
                continue
            std = float(np.std(values))
            stability[seg_id] = {
                "name": info["name"],
                "std_over_time": std,
                "mean_over_time": float(np.mean(values)),
                "rating": "stable"
                if std < 2.0
                else "moderate"
                if std < 5.0
                else "unstable",
                "n_scans": len(values),
            }
        return stability

    def detect_anomalies(self, results: list) -> list[dict]:
        """Identify scans whose overall signal deviates >2 sigma from the group median."""
        if len(results) < 4:
            return []

        means = np.array([r.overall_stats.get("mean", np.nan) for r in results])
        valid = ~np.isnan(means)
        if np.sum(valid) < 4:
            return []

        median = np.median(means[valid])
        mad = np.median(np.abs(means[valid] - median))
        scaled_mad = mad * 1.4826  # MAD -> std equivalent
        if scaled_mad < 0.5:
            return []  # All scans very similar - no anomalies

        anomalies = []
        for i, res in enumerate(results):
            if np.isnan(means[i]):
                continue
            z_score = abs(means[i] - median) / scaled_mad
            if z_score > 2.0:
                anomalies.append(
                    {
                        "label": res.label,
                        "index": i,
                        "mean_signal": float(means[i]),
                        "group_median": float(median),
                        "z_score": float(z_score),
                        "direction": "above" if means[i] > median else "below",
                    }
                )
        return anomalies
