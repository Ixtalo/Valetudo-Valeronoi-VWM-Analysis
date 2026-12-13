"""Central configuration constants for the vwm analysis package."""

# ─── Outlier filtering ─────────────────────────────────────────────────────────

# Spatial outlier: modified Z-score threshold (based on Median Absolute Deviation)
SPATIAL_Z_THRESHOLD = 4.0

# Signal outlier: Tukey's IQR fences multiplier (1.5=standard, 3.0=permissive)
SIGNAL_IQR_FACTOR = 3.0

# Minimum number of points required before applying ANY outlier filters
MIN_POINTS_FOR_FILTERING = 8

# Minimum IQR fence width in dBm (prevents over-filtering uniform signals)
MIN_FENCE_WIDTH_DBM = 10.0

# ─── Geometry / transform ──────────────────────────────────────────────────────

# Tolerance radius (in pixels) for segment hit detection during transform search
HIT_TOLERANCE_RADIUS = 2

# Radius (in pixels) around each measurement point for heatmap display region
HEATMAP_POINT_RADIUS = 8

# ─── Signal quality thresholds (dBm) ───────────────────────────────────────────

SIGNAL_GOOD_THRESHOLD = -65.0  # Above this = "good" coverage
SIGNAL_WEAK_THRESHOLD = -75.0  # Below this = "weak" / dead zone candidate
SIGNAL_DEAD_THRESHOLD = -85.0  # Below this = "dead zone"

# Minimum dead zone size in pixels to be reported
MIN_DEAD_ZONE_PIXELS = 20

# ─── 802.11 approximate bandwidth mapping (dBm → Mbps) ─────────────────────────
# Based on typical 802.11ac/ax MCS tables (rough approximation)
BANDWIDTH_TABLE = [
    (-50, 866),  # Excellent: MCS9, 80MHz
    (-55, 650),  # Very good: MCS8
    (-60, 433),  # Good: MCS7
    (-65, 289),  # Moderate: MCS5
    (-70, 173),  # Fair: MCS3
    (-75, 86),  # Weak: MCS1
    (-80, 43),  # Very weak: MCS0
    (-85, 14),  # Barely usable
    (-90, 0),  # Disconnected
]

# ─── Free-space path loss reference (for shadow/attenuation analysis) ──────────
FSPL_D0_LOSS_DB = 40.0  # Free-space loss at 1m, 2.4 GHz
FSPL_EXPONENT_FREESPACE = 2.0  # Path loss exponent in free space

# Iso-line contour levels (dBm)
ISO_LEVELS = [-85, -75, -65, -55, -45]
