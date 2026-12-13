"""Signal models: bandwidth estimation, letter grades and path-loss fitting."""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.stats import linregress

from .config import BANDWIDTH_TABLE, FSPL_D0_LOSS_DB, FSPL_EXPONENT_FREESPACE


class BandwidthEstimator:
    """Estimate approximate 802.11ac/ax throughput from signal strength."""

    @staticmethod
    def estimate(signal_dbm: float) -> float:
        """Estimate approximate throughput in Mbps based on signal strength.

        Uses a piecewise linear interpolation of typical 802.11ac/ax rates.
        This is a rough estimate - actual throughput depends on many factors
        (channel width, interference, client capabilities, etc.).
        """
        # Sort table by signal (descending = best first)
        table = sorted(BANDWIDTH_TABLE, key=lambda x: x[0], reverse=True)

        if signal_dbm >= table[0][0]:  # Above best entry -> cap at maximum
            return float(table[0][1])
        if signal_dbm <= table[-1][0]:  # Below worst entry -> zero
            return 0.0

        # Linear interpolation between adjacent entries
        for i in range(len(table) - 1):
            if table[i][0] >= signal_dbm >= table[i + 1][0]:
                sig_range = table[i][0] - table[i + 1][0]
                bw_range = table[i][1] - table[i + 1][1]
                fraction = (signal_dbm - table[i + 1][0]) / sig_range
                return table[i + 1][1] + fraction * bw_range
        return 0.0


class SignalGrade:
    """Assign a letter grade to a signal strength value."""

    @staticmethod
    def letter(signal_dbm: float) -> str:
        if signal_dbm >= -50:
            return "A+"
        elif signal_dbm >= -55:
            return "A"
        elif signal_dbm >= -60:
            return "B"
        elif signal_dbm >= -65:
            return "C"
        elif signal_dbm >= -70:
            return "D"
        elif signal_dbm >= -75:
            return "E"
        return "F"


class PathLossModel:
    """Log-distance path-loss modelling helpers."""

    @staticmethod
    def compute_distances(
        points: list, ref_x: float, ref_y: float, pixel_size_mm: int
    ) -> np.ndarray:
        """Compute Euclidean distance (in meters) from each point to a reference.

        Args:
            points: measurement points (raw coordinates)
            ref_x, ref_y: reference position (AP/charger) in the SAME coord space
            pixel_size_mm: size of one pixel in millimeters (for unit conversion)
        """
        if not points:
            return np.array([])
        coords = np.array([[p.x, p.y] for p in points], dtype=float)
        ref = np.array([ref_x, ref_y])
        distances_px = np.linalg.norm(coords - ref, axis=1)
        # Convert pixels to meters: px * pixel_size_mm / 1000
        return distances_px * pixel_size_mm / 1000.0

    @staticmethod
    def fit(distances_m: np.ndarray, signals_dbm: np.ndarray) -> Optional[dict]:
        """Fit a log-distance path loss model to measured data.

        Model: signal_dBm = A + B * log10(distance), where B = -10*n.
        Returns dict with fitted parameters, or None if insufficient data.
        """
        # Filter out zero distances (measurement at AP location)
        valid = distances_m > 0.5  # Minimum 0.5m to avoid log(0) issues
        if np.sum(valid) < 3:
            return None

        d = distances_m[valid]
        s = signals_dbm[valid]
        log_d = np.log10(d)

        slope, intercept, r_value, p_value, std_err = linregress(log_d, s)
        n = -slope / 10.0  # Path loss exponent: slope = -10*n

        return {
            "exponent_n": float(n),
            "intercept_dbm": float(intercept),  # ~TX power at 1m
            "r_squared": float(r_value**2),
            "p_value": float(p_value),
            "std_err": float(std_err),
            "n_points": int(np.sum(valid)),
        }

    @staticmethod
    def theoretical_at_distance(
        distance_m: float, tx_power_dbm: float = -30.0
    ) -> float:
        """Compute theoretical free-space path loss signal at given distance.

        Simplified FSPL for 2.4 GHz: FSPL(d) ~= 40 + 20*log10(d) for d in meters.
        Returns expected signal in dBm.
        """
        if distance_m < 0.1:
            return tx_power_dbm
        fspl = FSPL_D0_LOSS_DB + 10 * FSPL_EXPONENT_FREESPACE * np.log10(distance_m)
        return tx_power_dbm - fspl
