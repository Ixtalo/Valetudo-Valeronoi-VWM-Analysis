"""Streamlit interactive dashboard for VWM WiFi signal analysis.

Run:  streamlit run dashboard.py [-- INPUTFOLDER]
"""

from __future__ import annotations

import hashlib
import logging
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Optional

import diskcache
import matplotlib

matplotlib.use("Agg")  # non-interactive backend; must precede pyplot import
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from vwm.analyzer import DocumentAnalyzer
from vwm.config import SIGNAL_GOOD_THRESHOLD
from vwm.coverage import CoverageAnalyzer
from vwm.grid import SignalGrid
from vwm.loader import VwmLoader
from vwm.models import AnalysisResult
from vwm.ranking import PassFailAssessor, RoomRanker, WallAttenuationEstimator
from vwm.signal_models import BandwidthEstimator, SignalGrade
from vwm.temporal import TemporalAnalyzer
from vwm.visualization import (
    BandwidthVisualizer,
    CoverageSummaryVisualizer,
    DeadZoneVisualizer,
    DifferenceVisualizer,
    GradientVisualizer,
    HeatmapVisualizer,
    IsoLineVisualizer,
)

### ─── Logging ───────────────────────────────────────────────────────────────────

_log = logging.getLogger("vwm.dashboard")
_log.setLevel(logging.DEBUG)
if not _log.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s  [DASHBOARD]  %(levelname)-5s  %(message)s",
            datefmt="%H:%M:%S",
        )
    )
    _log.addHandler(_h)
    _log.propagate = False  # don't double-print via root logger

### ─── Page config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="VWM WiFi Dashboard",
    page_icon="📶",
    layout="wide",
    initial_sidebar_state="expanded",
)

### ─── Constants ────────────────────────────────────────────────────────────────


def _input_folder() -> Optional[Path]:
    """Return the optional INPUTFOLDER CLI argument (``streamlit run dashboard.py -- DIR``)."""
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    return Path(args[0]).expanduser() if args else None


_CACHE_DIR = Path.home() / ".cache" / "vwm-dashboard"

_VIZ_MAP: dict[str, type] = {
    "Heatmap": HeatmapVisualizer,
    "Isolines": IsoLineVisualizer,
    "Bandwidth": BandwidthVisualizer,
    "Dead Zones": DeadZoneVisualizer,
    "Gradient": GradientVisualizer,
    "Coverage": CoverageSummaryVisualizer,
}

_GRADE_COLORS = {
    "A+": "#2ecc71",
    "A": "#27ae60",
    "B": "#f1c40f",
    "C": "#e67e22",
    "D": "#e74c3c",
    "E": "#c0392b",
    "F": "#7f0000",
}
_GRADE_ORDER = ["A+", "A", "B", "C", "D", "E", "F"]

### ─── Persistent cache (diskcache) ─────────────────────────────────────────────


@st.cache_resource
def _disk_cache() -> diskcache.Cache:
    """Single diskcache instance shared across all Streamlit reruns."""
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return diskcache.Cache(str(_CACHE_DIR))


def _fhash(data: bytes) -> str:
    """Short SHA-256 fingerprint used as diskcache key component."""
    return hashlib.sha256(data).hexdigest()[:20]


def _results_key(results: list[AnalysisResult], hashes: dict[str, str]) -> str:
    """Deterministic fingerprint for an ordered list of AnalysisResults."""
    combined = "|".join(hashes.get(r.label, r.label) for r in results)
    return hashlib.sha256(combined.encode()).hexdigest()[:20]


### ─── Rerun stats (module-level, single-user dev tool) ─────────────────────────

_rs: dict[str, int] = {"rerun": 0, "hits": 0, "misses": 0}


def _cached(
    cache: diskcache.Cache,
    key: str,
    fn: Callable,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Return cached value; log HIT/MISS at INFO level so tab switches are visible."""
    if key in cache:
        _rs["hits"] += 1
        _log.info("· HIT    %s", key)
        return cache[key]

    _rs["misses"] += 1
    _log.info("▶ MISS   %s  →  %s()", key, fn.__name__)
    value = fn(*args, **kwargs)
    cache[key] = value
    _log.info("✓ STORED %s", key)
    return value


### ─── Loading ──────────────────────────────────────────────────────────────────


def _load_one(
    data: bytes,
    filename: str,
    cache: diskcache.Cache,
) -> Optional[AnalysisResult]:
    """Load & analyze one .vwm file; persist AnalysisResult in diskcache."""
    key = f"result:{_fhash(data)}:{Path(filename).stem}"
    if key in cache:
        _rs["hits"] += 1
        _log.info("· HIT    %s  (%s)", key, filename)
        return cache[key]  # type: ignore[return-value]

    _rs["misses"] += 1
    _log.info("▶ MISS   %s  →  analyzing %s", key, filename)
    with tempfile.NamedTemporaryFile(suffix=".vwm", delete=False, mode="wb") as fh:
        fh.write(data)
        tmp = fh.name
    try:
        label = VwmLoader.extract_timestamp(filename)
        result = DocumentAnalyzer().analyze(VwmLoader.load(tmp), label)
        cache[key] = result
        _log.info("✓ STORED %s", key)
        return result
    except Exception as exc:
        _log.error("✗ FAIL   %s  →  %s", filename, exc)
        st.error(f"**{filename}**: {exc}")
        return None
    finally:
        Path(tmp).unlink(missing_ok=True)


### ─── Render helper ────────────────────────────────────────────────────────────


def _render(
    viz_cls: type,
    cache_key: str,
    cache: diskcache.Cache,
    *render_args,
) -> Optional[bytes]:
    """Render any visualizer to PNG bytes; result is cached in diskcache."""
    if cache_key in cache:
        _rs["hits"] += 1
        _log.info("· HIT    %s", cache_key)
        return cache[cache_key]  # type: ignore[return-value]

    _rs["misses"] += 1
    _log.info("▶ MISS   %s  →  %s.render()", cache_key, viz_cls.__name__)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as fh:
        tmp = fh.name
    try:
        viz_cls().render(*render_args, tmp)
        img_bytes = Path(tmp).read_bytes()
        cache[cache_key] = img_bytes
        _log.info("✓ STORED %s  (%d bytes)", cache_key, len(img_bytes))
        return img_bytes
    except Exception as exc:
        _log.warning("✗ FAIL   %s  →  %s: %s", cache_key, viz_cls.__name__, exc)
        st.warning(f"Render failed ({viz_cls.__name__}): {exc}")
        return None
    finally:
        Path(tmp).unlink(missing_ok=True)


### ─── DataFrame builders (pandas) ──────────────────────────────────────────────


def _df_scans(results: list[AnalysisResult]) -> pd.DataFrame:
    """One row per scan – overall statistics."""
    rows = []
    for r in results:
        ov = r.overall_stats
        if not ov:
            continue
        rows.append(
            {
                "Label": r.label,
                "N pts": ov["count"],
                "Median dBm": round(ov["median"], 1),
                "Mean dBm": round(ov["mean"], 1),
                "Min dBm": round(ov["min"], 1),
                "Max dBm": round(ov["max"], 1),
                "Std": round(ov["std"], 1),
                "~Mbps": round(BandwidthEstimator.estimate(ov["median"])),
                "Grade": SignalGrade.letter(ov["median"]),
            }
        )
    return pd.DataFrame(rows)


def _df_rooms(results: list[AnalysisResult]) -> pd.DataFrame:
    """Long format: one row per (scan, room)."""
    rows = [
        {
            "Scan": r.label,
            "Room": s["name"],
            "Median dBm": round(s["median"], 1),
            "Mean dBm": round(s["mean"], 1),
            "Min dBm": round(s["min"], 1),
            "Max dBm": round(s["max"], 1),
            "Count": s["count"],
            "Grade": SignalGrade.letter(s["median"]),
        }
        for r in results
        for sid, s in r.room_stats.items()
        if sid != "_unassigned"
    ]
    return pd.DataFrame(rows)


def _df_coverage(results: list[AnalysisResult]) -> pd.DataFrame:
    """Coverage statistics per scan."""
    analyzer = CoverageAnalyzer()
    rows = []
    for r in results:
        if not r.raw_points or len(r.raw_points) < 3:
            continue
        try:
            cov = analyzer.coverage_stats(SignalGrid.from_result(r))
        except Exception:
            continue
        if not cov.get("total_pixels"):
            continue
        rows.append(
            {
                "Scan": r.label,
                "Good %": round(cov["good"]["pct"], 1),
                "Moderate %": round(cov["moderate"]["pct"], 1),
                "Weak %": round(cov["weak"]["pct"], 1),
                "Dead %": round(cov["dead"]["pct"], 1),
                "Usable %": round(cov["coverage_usable_pct"], 1),
                "Mean dBm": round(cov["mean_signal"], 1),
            }
        )
    return pd.DataFrame(rows)


### ─── Coverage helpers (module-level so they are pickling-safe) ────────────────


def _compute_dead_zones(result: AnalysisResult) -> list:
    """Compute dead zones for a single result (used with _cached)."""
    return CoverageAnalyzer().dead_zones(SignalGrid.from_result(result))


### ─── Plotly helpers ───────────────────────────────────────────────────────────


def _add_threshold_line(fig: go.Figure, threshold: float) -> None:
    """Add a dashed green threshold annotation to a plotly figure."""
    fig.add_hline(
        y=threshold,
        line_dash="dash",
        line_color="limegreen",
        annotation_text=f"Threshold ({threshold:.0f} dBm)",
        annotation_position="bottom right",
    )


### ─── Tab: Overview ────────────────────────────────────────────────────────────


def _tab_overview(
    results: list[AnalysisResult],
    threshold: float,
    hashes: dict[str, str],
    cache: diskcache.Cache,
) -> None:
    valid = [r for r in results if r.overall_stats]
    if not valid:
        st.warning("No valid scans loaded.")
        return

    # Cached scan summary DataFrame
    df = _cached(cache, f"df_scans:{_results_key(valid, hashes)}", _df_scans, valid)

    medians = [r.overall_stats["median"] for r in valid]
    n_pass = sum(1 for m in medians if m >= threshold)
    n_fail = len(medians) - n_pass

    # KPI row
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("📁 Scans", len(valid))
    c2.metric("📶 Avg Median", f"{np.mean(medians):.1f} dBm")
    c3.metric("🏆 Best", f"{max(medians):.1f} dBm")
    c4.metric("✅ Pass", n_pass)
    c5.metric("❌ Fail", n_fail)
    st.divider()

    col_tbl, col_grade = st.columns([3, 2])

    with col_tbl:
        st.subheader("Scan Summary")

        def _color_median(v: float) -> str:
            if v >= threshold:
                return "color:#27ae60;font-weight:bold"
            if v >= threshold - 10.0:
                return "color:#e67e22;font-weight:bold"
            return "color:#e74c3c;font-weight:bold"

        st.dataframe(
            df.style.map(_color_median, subset=["Median dBm"]),
            width="stretch",
            hide_index=True,
        )

    with col_grade:
        st.subheader("Grade Distribution")
        gc = (
            pd.Series([SignalGrade.letter(m) for m in medians])
            .value_counts()
            .reindex(_GRADE_ORDER)
            .fillna(0)
            .astype(int)
            .reset_index()
        )
        gc.columns = ["Grade", "Count"]
        gc = gc[gc["Count"] > 0]
        fig_g = px.bar(
            gc,
            x="Grade",
            y="Count",
            color="Grade",
            color_discrete_map=_GRADE_COLORS,
            category_orders={"Grade": _GRADE_ORDER},
            text="Count",
        )
        fig_g.update_layout(showlegend=False, height=290, margin=dict(t=5, b=0))
        st.plotly_chart(fig_g, width="stretch")

    # Signal trend (only when > 1 scan)
    if len(valid) > 1:
        st.subheader("Signal Trend")
        lbls = [r.label for r in valid]
        fig_t = go.Figure()
        fig_t.add_trace(
            go.Scatter(
                x=lbls,
                y=[r.overall_stats["max"] for r in valid],
                mode="lines",
                name="Max",
                line=dict(color="lightgreen", dash="dot", width=1),
            )
        )
        fig_t.add_trace(
            go.Scatter(
                x=lbls,
                y=[r.overall_stats["min"] for r in valid],
                mode="lines",
                name="Min",
                line=dict(color="salmon", dash="dot", width=1),
                fill="tonexty",
                fillcolor="rgba(0,200,0,0.07)",
            )
        )
        fig_t.add_trace(
            go.Scatter(
                x=lbls,
                y=[r.overall_stats["median"] for r in valid],
                mode="lines+markers",
                name="Median",
                line=dict(color="royalblue", width=2.5),
                marker=dict(size=6),
            )
        )
        _add_threshold_line(fig_t, threshold)
        fig_t.update_layout(
            xaxis_tickangle=-30,
            height=340,
            yaxis_title="Signal (dBm)",
            margin=dict(t=5),
        )
        st.plotly_chart(fig_t, width="stretch")


### ─── Tab: Heatmap ─────────────────────────────────────────────────────────────


def _tab_heatmap(
    results: list[AnalysisResult],
    hashes: dict[str, str],
    cache: diskcache.Cache,
) -> None:
    if not results:
        st.info("Upload .vwm files to see floor plan visualizations.")
        return

    col_ctrl, col_img = st.columns([1, 3])

    with col_ctrl:
        sel = st.selectbox("Scan", [r.label for r in results], key="hm_scan")
        vname = st.selectbox("Visualization", list(_VIZ_MAP.keys()), key="hm_viz")
        res = next((r for r in results if r.label == sel), results[0])
        ov = res.overall_stats
        st.divider()
        if ov:
            st.metric("Median", f"{ov['median']:.1f} dBm")
            st.metric("Grade", SignalGrade.letter(ov["median"]))
            st.metric("~Mbps", f"{BandwidthEstimator.estimate(ov['median']):.0f}")
            st.metric("N pts", ov["count"])
        fi = res.filter_info
        st.caption(
            f"**Filter**  \n"
            f"Before: {fi.get('total_before', 0)}  \n"
            f"After: {fi.get('total_after', 0)}  \n"
            f"Spatial -: {fi.get('spatial_removed', 0)}  \n"
            f"Signal -: {fi.get('signal_removed', 0)}"
        )

    with col_img:
        viz_cls = _VIZ_MAP[vname]
        cache_key = f"img:{hashes.get(sel, sel)}:{viz_cls.name}"
        with st.spinner(f"Rendering {vname}…"):
            img = _render(viz_cls, cache_key, cache, res)
        if img:
            st.image(img, width="stretch")
        else:
            st.error("Render failed – not enough measurement points?")


### ─── Tab: Temporal ────────────────────────────────────────────────────────────


def _tab_temporal(
    results: list[AnalysisResult],
    threshold: float,
    hashes: dict[str, str],
    cache: diskcache.Cache,
) -> None:
    if len(results) < 2:
        st.info("Need at least 2 scans for temporal analysis.")
        return

    ta = TemporalAnalyzer()
    lbls = [r.label for r in results]
    rkey = _results_key(results, hashes)

    # All three TemporalAnalyzer calls are cached individually so partial
    # invalidation works if only one result changes.
    drift = _cached(cache, f"temporal_drift:{rkey}", ta.drift_analysis, results)
    stab = _cached(cache, f"temporal_stab:{rkey}", ta.stability_scores, results)
    anom = _cached(cache, f"temporal_anom:{rkey}", ta.detect_anomalies, results)

    # ── Overall time series with P10/P90 confidence band
    st.subheader("Overall Signal over Time")
    fig_o = go.Figure()
    fig_o.add_trace(
        go.Scatter(
            x=lbls,
            y=[r.overall_stats.get("p90") for r in results],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            name="P90",
        )
    )
    fig_o.add_trace(
        go.Scatter(
            x=lbls,
            y=[r.overall_stats.get("p10") for r in results],
            mode="lines",
            line=dict(width=0),
            name="P10–P90",
            fill="tonexty",
            fillcolor="rgba(100,149,237,0.18)",
        )
    )
    fig_o.add_trace(
        go.Scatter(
            x=lbls,
            y=[r.overall_stats.get("mean") for r in results],
            mode="lines+markers",
            name="Mean",
            line=dict(color="royalblue", width=2),
            marker=dict(size=5),
        )
    )
    _add_threshold_line(fig_o, threshold)
    fig_o.update_layout(xaxis_tickangle=-30, height=360, yaxis_title="dBm")
    st.plotly_chart(fig_o, width="stretch")

    # ── Per-room time series
    all_rooms: dict[str, str] = {}
    for r in results:
        for sid, s in r.room_stats.items():
            if sid != "_unassigned":
                all_rooms.setdefault(sid, s["name"])

    if all_rooms:
        st.subheader("Signal per Room over Time")
        sel_rooms = st.multiselect(
            "Rooms to display",
            list(all_rooms.values()),
            default=list(all_rooms.values())[:8],
            key="te_rooms",
        )
        palette = px.colors.qualitative.T10
        fig_r = go.Figure()
        for i, (sid, rname) in enumerate(sorted(all_rooms.items())):
            if rname not in sel_rooms:
                continue
            fig_r.add_trace(
                go.Scatter(
                    x=lbls,
                    y=[
                        r.room_stats[sid]["median"] if sid in r.room_stats else None
                        for r in results
                    ],
                    mode="lines+markers",
                    name=rname,
                    line=dict(color=palette[i % len(palette)], width=1.8),
                    marker=dict(size=4),
                    connectgaps=False,
                )
            )
        _add_threshold_line(fig_r, threshold)
        fig_r.update_layout(xaxis_tickangle=-30, height=360, yaxis_title="Median dBm")
        st.plotly_chart(fig_r, width="stretch")

    st.divider()

    # ── Drift analysis + stability side by side
    col_d, col_s = st.columns(2)

    with col_d:
        st.subheader("Drift Analysis")
        if "overall" in drift:
            d = drift["overall"]
            emoji = {"degrading": "🔴", "improving": "🟢", "stable": "🟡"}.get(
                d["trend"], "⚪"
            )
            st.markdown(
                f"**Overall trend:** {emoji} `{d['trend'].upper()}`  \n"
                f"Slope `{d['slope_db_per_scan']:+.3f}` dB/scan  "
                f"R² `{d['r_squared']:.3f}`  p `{d['p_value']:.4f}`"
            )
        if drift.get("rooms"):
            rd_df = pd.DataFrame(
                [
                    {
                        "Room": v["name"],
                        "Trend": v["trend"],
                        "Slope": round(v["slope_db_per_scan"], 3),
                        "R²": round(v["r_squared"], 3),
                    }
                    for v in drift["rooms"].values()
                ]
            ).sort_values("Slope")
            st.dataframe(rd_df, width="stretch", hide_index=True)

    with col_s:
        st.subheader("Room Stability (σ over Time)")
        if stab:

            def _color_rating(v: str) -> str:
                return {
                    "STABLE": "color:#27ae60;font-weight:bold",
                    "MODERATE": "color:#e67e22",
                    "UNSTABLE": "color:#e74c3c;font-weight:bold",
                }.get(v, "")

            stab_df = pd.DataFrame(
                [
                    {
                        "Room": info["name"],
                        "σ dBm": round(info["std_over_time"], 2),
                        "Mean": round(info["mean_over_time"], 1),
                        "Rating": info["rating"].upper(),
                    }
                    for info in stab.values()
                ]
            ).sort_values("σ dBm")
            st.dataframe(
                stab_df.style.map(_color_rating, subset=["Rating"]),
                width="stretch",
                hide_index=True,
            )

    # ── Anomalies
    if anom:
        st.subheader("⚠️ Anomalous Scans")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Scan": a["label"],
                        "Mean dBm": round(a["mean_signal"], 1),
                        "Group Median": round(a["group_median"], 1),
                        "Z-Score": round(a["z_score"], 2),
                        "Direction": a["direction"],
                    }
                    for a in anom
                ]
            ),
            width="stretch",
            hide_index=True,
        )
    else:
        st.success("✅ No temporal anomalies detected.")


### ─── Tab: Rooms ───────────────────────────────────────────────────────────────


def _tab_rooms(
    results: list[AnalysisResult],
    threshold: float,
    hashes: dict[str, str],
    cache: diskcache.Cache,
) -> None:
    if not results:
        return

    latest = results[-1]
    latest_hash = hashes.get(latest.label, latest.label)
    rkey = _results_key(results, hashes)

    # Threshold is part of the pass/fail key because it affects the result.
    ranking = _cached(cache, f"ranking:{latest_hash}", RoomRanker().rank, latest)
    pf_items = _cached(
        cache,
        f"passfail:{latest_hash}:{threshold:.1f}",
        PassFailAssessor().assess,
        latest,
        threshold,
    )
    atts = _cached(
        cache,
        f"wallatten:{latest_hash}",
        WallAttenuationEstimator().estimate,
        latest,
        latest.adjacencies,
    )
    room_df = _cached(cache, f"df_rooms:{rkey}", _df_rooms, results)

    rdf = (
        pd.DataFrame(
            [
                {
                    "#": i + 1,
                    "Room": r["name"],
                    "Grade": r["grade"],
                    "Median dBm": round(r["median_signal"], 1),
                    "~Mbps": round(r["est_bandwidth_mbps"]),
                    "Area m²": round(r["area_m2"], 1),
                }
                for i, r in enumerate(ranking)
            ]
        )
        if ranking
        else pd.DataFrame()
    )

    col_l, col_r = st.columns([3, 2])

    with col_l:
        st.subheader("Room Ranking – Latest Scan")
        if not rdf.empty:

            def _color_grade(v: str) -> str:
                c = _GRADE_COLORS.get(v, "#aaa")
                return f"background:{c}22;color:{c};font-weight:bold"

            st.dataframe(
                rdf.style.map(_color_grade, subset=["Grade"]),
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("No room assignments found in latest scan.")

    with col_r:
        st.subheader(f"Pass / Fail  ({threshold:.0f} dBm)")
        for a in pf_items:
            icon = "✅" if a["status"] == "PASS" else "❌"
            st.markdown(
                f"{icon} **{a['name']}**  `{a['median_signal']:.1f} dBm`  "
                f"margin `{a['margin_db']:+.1f} dB`"
            )

    # Room bar chart
    if not rdf.empty:
        fig_b = px.bar(
            rdf,
            x="Room",
            y="Median dBm",
            color="Grade",
            color_discrete_map=_GRADE_COLORS,
            text="Grade",
            title="Room Signal Strength (Latest Scan)",
        )
        _add_threshold_line(fig_b, threshold)
        fig_b.update_layout(showlegend=False, height=350, xaxis_tickangle=-20)
        st.plotly_chart(fig_b, width="stretch")

    # Box plot across all scans
    if not room_df.empty and len(results) > 1:
        st.subheader("Signal Distribution per Room (All Scans)")
        fig_bx = px.box(
            room_df,
            x="Room",
            y="Median dBm",
            color="Room",
            points="all",
            hover_data=["Scan", "Count"],
            title="Median Signal Distribution per Room",
        )
        _add_threshold_line(fig_bx, threshold)
        fig_bx.update_layout(showlegend=False, height=400, xaxis_tickangle=-20)
        st.plotly_chart(fig_bx, width="stretch")

    # Wall attenuation
    if atts:
        st.subheader("Wall Attenuation Estimates (Adjacent Rooms)")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Room A": a["room_a"],
                        "Room B": a["room_b"],
                        "Δ dB": round(a["delta_db"], 1),
                        "Stronger": a["stronger_side"],
                    }
                    for a in atts[:10]
                ]
            ),
            width="stretch",
            hide_index=True,
        )


### ─── Tab: Coverage ────────────────────────────────────────────────────────────


def _tab_coverage(
    results: list[AnalysisResult],
    hashes: dict[str, str],
    cache: diskcache.Cache,
) -> None:
    rkey = _results_key(results, hashes)
    cov_df = _cached(cache, f"df_coverage:{rkey}", _df_coverage, results)

    if cov_df.empty:
        st.warning("Not enough data (need ≥ 3 measurement points per scan).")
        return

    # Stacked bar chart
    st.subheader("Coverage Quality Distribution")
    fig_s = go.Figure()
    for col, color in [
        ("Good %", "#4caf50"),
        ("Moderate %", "#fdd835"),
        ("Weak %", "#ff9800"),
        ("Dead %", "#d32f2f"),
    ]:
        fig_s.add_trace(
            go.Bar(
                name=col.replace(" %", ""),
                x=cov_df["Scan"],
                y=cov_df[col],
                marker_color=color,
            )
        )
    fig_s.update_layout(
        barmode="stack", xaxis_tickangle=-30, yaxis_title="%", height=360
    )
    st.plotly_chart(fig_s, width="stretch")

    if len(cov_df) > 1:
        fig_l = px.line(
            cov_df,
            x="Scan",
            y=["Good %", "Usable %"],
            markers=True,
            title="Good / Usable Coverage Over Time",
        )
        fig_l.update_layout(xaxis_tickangle=-30, height=300, yaxis_title="%")
        st.plotly_chart(fig_l, width="stretch")

    st.dataframe(cov_df, width="stretch", hide_index=True)

    # Dead zone map
    st.divider()
    st.subheader("Dead Zone Map")
    valid_labels = [r.label for r in results if r.raw_points and len(r.raw_points) >= 3]
    if not valid_labels:
        return

    sel = st.selectbox("Select Scan", valid_labels, key="cv_sel")
    res = next((r for r in results if r.label == sel), results[0])
    ck = f"img:{hashes.get(sel, sel)}:{DeadZoneVisualizer.name}"

    with st.spinner("Rendering dead zone map…"):
        img = _render(DeadZoneVisualizer, ck, cache, res)

    if img:
        col_img, col_stat = st.columns([3, 1])
        with col_img:
            st.image(img, width="stretch")
        with col_stat:
            dz_key = f"dead_zones:{hashes.get(sel, sel)}"
            try:
                dzs = _cached(cache, dz_key, _compute_dead_zones, res)
                st.metric("Dead Zones", len(dzs))
                if dzs:
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {
                                    "Zone": dz["id"],
                                    "Px": dz["size_pixels"],
                                    "dBm": round(dz["mean_signal"], 1),
                                }
                                for dz in dzs
                            ]
                        ),
                        hide_index=True,
                    )
            except Exception:
                pass


### ─── Tab: Compare ─────────────────────────────────────────────────────────────


def _tab_compare(
    results: list[AnalysisResult],
    hashes: dict[str, str],
    cache: diskcache.Cache,
) -> None:
    if len(results) < 2:
        st.info("Need at least 2 scans to compare.")
        return

    lbls = [r.label for r in results]
    ca, cb = st.columns(2)
    with ca:
        la = st.selectbox("Scan A  (baseline)", lbls, index=0, key="cm_a")
    with cb:
        lb = st.selectbox(
            "Scan B  (comparison)", lbls, index=min(1, len(lbls) - 1), key="cm_b"
        )

    if la == lb:
        st.warning("Select two different scans.")
        return

    ra = next(r for r in results if r.label == la)
    rb = next(r for r in results if r.label == lb)

    # Stats comparison
    st.subheader("Statistics Comparison")

    def _stat_dict(r: AnalysisResult) -> dict:
        ov = r.overall_stats
        return {
            "Median dBm": round(ov.get("median", 0), 1),
            "Mean dBm": round(ov.get("mean", 0), 1),
            "Min dBm": round(ov.get("min", 0), 1),
            "Max dBm": round(ov.get("max", 0), 1),
            "Std": round(ov.get("std", 0), 2),
            "Grade": SignalGrade.letter(ov.get("median", -100)),
            "~Mbps": round(BandwidthEstimator.estimate(ov.get("median", -100))),
        }

    sa, sb = _stat_dict(ra), _stat_dict(rb)

    # Convert all values to str to avoid PyArrow mixed-type (float + str) errors
    # when the column contains both numeric values and grade letters like "A+".
    st.dataframe(
        pd.DataFrame(
            {
                "Metric": list(sa.keys()),
                f"A: {la[:22]}": [str(v) for v in sa.values()],
                f"B: {lb[:22]}": [str(v) for v in sb.values()],
            }
        ),
        width="stretch",
        hide_index=True,
    )

    # Room delta bar chart
    common = {s for s in ra.room_stats if s in rb.room_stats and s != "_unassigned"}
    if common:
        st.subheader("Room-level Delta  (B − A)")
        delta_rows = sorted(
            [
                {
                    "Room": ra.room_stats[s]["name"],
                    "A dBm": round(ra.room_stats[s]["median"], 1),
                    "B dBm": round(rb.room_stats[s]["median"], 1),
                    "Δ dB": round(
                        rb.room_stats[s]["median"] - ra.room_stats[s]["median"], 1
                    ),
                }
                for s in common
            ],
            key=lambda x: x["Δ dB"],
        )
        fig_d = px.bar(
            pd.DataFrame(delta_rows),
            x="Room",
            y="Δ dB",
            color="Δ dB",
            color_continuous_scale="RdBu",
            color_continuous_midpoint=0,
            title="Signal Delta per Room: B − A",
            text="Δ dB",
        )
        fig_d.add_hline(y=0, line_color="black", line_width=1)
        fig_d.update_layout(height=380, xaxis_tickangle=-20)
        st.plotly_chart(fig_d, width="stretch")

    # Spatial difference map
    st.subheader("Spatial Difference Map")
    diff_key = f"diff:{hashes.get(la, la)}:{hashes.get(lb, lb)}"
    with st.spinner("Rendering difference map…"):
        img = _render(DifferenceVisualizer, diff_key, cache, ra, rb)
    if img:
        st.image(img, width="stretch")
    else:
        st.error("Difference map unavailable (need floor plan in both scans).")


### ─── Fragment wrappers (Streamlit ≥ 1.33) ─────────────────────────────────────
# Fragments re-run only when a widget INSIDE them fires.
# Full reruns (e.g. slider, new upload) still re-run all fragments normally.


@st.fragment
def _frag_heatmap(
    results: list[AnalysisResult],
    hashes: dict[str, str],
    cache: diskcache.Cache,
) -> None:
    """Heatmap tab as isolated fragment – scan selector changes stay local."""
    _tab_heatmap(results, hashes, cache)


@st.fragment
def _frag_coverage(
    results: list[AnalysisResult],
    hashes: dict[str, str],
    cache: diskcache.Cache,
) -> None:
    """Coverage tab as isolated fragment – scan selector changes stay local."""
    _tab_coverage(results, hashes, cache)


@st.fragment
def _frag_compare(
    results: list[AnalysisResult],
    hashes: dict[str, str],
    cache: diskcache.Cache,
) -> None:
    """Compare tab as isolated fragment – A/B selectors changes stay local."""
    _tab_compare(results, hashes, cache)


### ─── Main ─────────────────────────────────────────────────────────────────────


def main() -> None:
    """Streamlit application entry point."""
    # ── Rerun marker ─────────────────────────────────────────────────────────
    _rs["rerun"] += 1
    _rs["hits"] = 0
    _rs["misses"] = 0
    _log.info(
        "══ RERUN #%d ════════════════════════════════════════════════", _rs["rerun"]
    )

    st.title("📶 VWM WiFi Signal Dashboard")
    st.caption("Interactive analysis of Valetudo/Valeronoi `.vwm` WiFi map files")

    cache = _disk_cache()

    # ── Sidebar ───────────────────────────────────────────────────────────────
    with st.sidebar:
        st.header("⚙️ Settings")
        folder = _input_folder()
        if folder is not None:
            if folder.is_dir():
                st.caption(f"📁 {folder}")
            else:
                st.error(f"Input folder not found: {folder}")
        uploaded = st.file_uploader(
            "Upload .vwm files",
            type=["vwm"],
            accept_multiple_files=True,
        )
        st.divider()
        threshold = float(
            st.slider(
                "Signal Threshold (dBm)",
                min_value=-90,
                max_value=-40,
                value=int(SIGNAL_GOOD_THRESHOLD),
                step=1,
            )
        )
        st.divider()
        cc, ci = st.columns(2)
        with cc:
            if st.button("🗑 Clear Cache", width="stretch"):
                cache.clear()
                _log.info("Cache cleared by user.")
                st.rerun()
        with ci:
            st.caption(f"{len(cache)}\ncached entries")

    # ── Welcome screen ────────────────────────────────────────────────────────
    folder_files = (
        sorted(folder.glob("*.vwm")) if folder is not None and folder.is_dir() else []
    )
    if not uploaded and not folder_files:
        st.info("**👈 Upload one or more `.vwm` files** in the sidebar to get started.")
        _log.info("══ RERUN #%d done  (no files)  hits=0  misses=0 ══", _rs["rerun"])
        return

    # ── File bytes: read once per upload, cache in session_state ─────────────
    # Avoids re-reading the upload buffer on every Streamlit rerun (tab switch etc.)
    if "file_bytes" not in st.session_state:
        st.session_state.file_bytes: dict[str, bytes] = {}

    # Evict files that are no longer in the uploader
    current_keys = {f"{uf.name}:{uf.size}" for uf in uploaded}
    for stale in [k for k in st.session_state.file_bytes if k not in current_keys]:
        del st.session_state.file_bytes[stale]
        _log.info("EVICT  session_state  key=%s", stale)

    file_list: list[tuple[str, bytes]] = [
        (f.name, f.read_bytes()) for f in folder_files
    ]
    for uf in uploaded:
        sk = f"{uf.name}:{uf.size}"
        if sk not in st.session_state.file_bytes:
            data = uf.read()
            st.session_state.file_bytes[sk] = data
            _log.info("READ   %s  (%d bytes)", uf.name, len(data))
        else:
            data = st.session_state.file_bytes[sk]
            _log.info("· SS    %s  (session_state hit, no re-read)", uf.name)
        file_list.append((uf.name, data))

    # ── Load & analyze ────────────────────────────────────────────────────────
    results: list[AnalysisResult] = []
    hashes: dict[str, str] = {}

    with st.spinner(f"Loading {len(file_list)} file(s)…"):
        for filename, data in file_list:
            r = _load_one(data, filename, cache)
            if r:
                results.append(r)
                hashes[r.label] = _fhash(data)

    if not results:
        st.error("No valid results loaded.")
        _log.info("══ RERUN #%d done  (no results) ══", _rs["rerun"])
        return

    results.sort(key=lambda r: r.label)

    n_sig = sum(
        1
        for r in results
        if r.filter_info.get("total_after", 0) > 1 and r.transform.hits > 3
    )
    st.success(
        f"✅ **{len(results)}** scan(s) loaded  ·  **{n_sig}** significant  ·  "
        f"Threshold **{threshold:.0f} dBm**"
    )

    # ── Tabs ──────────────────────────────────────────────────────────────────
    t_ov, t_hm, t_te, t_rm, t_cv, t_cm = st.tabs(
        [
            "📊 Overview",
            "🗺️ Heatmap",
            "📈 Temporal",
            "🏠 Rooms",
            "📡 Coverage",
            "🔄 Compare",
        ]
    )

    with t_ov:
        _tab_overview(results, threshold, hashes, cache)
    with t_hm:
        _frag_heatmap(results, hashes, cache)
    with t_te:
        _tab_temporal(results, threshold, hashes, cache)
    with t_rm:
        _tab_rooms(results, threshold, hashes, cache)
    with t_cv:
        _frag_coverage(results, hashes, cache)
    with t_cm:
        _frag_compare(results, hashes, cache)

    # ── Rerun summary ─────────────────────────────────────────────────────────
    _log.info(
        "══ RERUN #%d done  hits=%-3d  misses=%-3d  (total cache entries: %d) ══",
        _rs["rerun"],
        _rs["hits"],
        _rs["misses"],
        len(cache),
    )


if __name__ == "__main__":
    main()
