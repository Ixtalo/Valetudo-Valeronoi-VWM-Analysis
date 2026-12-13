# vwm/cli.py
"""Command-line interface and top-level orchestration."""

from __future__ import annotations

import hashlib
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Annotated, Optional

import diskcache
import typer
from joblib import Parallel, delayed
from loguru import logger
from tqdm import tqdm

from .analyzer import DocumentAnalyzer
from .config import SIGNAL_GOOD_THRESHOLD
from .loader import VwmLoader
from .reporting import ReportPrinter
from .visualization import (
    AnimationVisualizer,
    BandwidthVisualizer,
    CoverageSummaryVisualizer,
    DeadZoneVisualizer,
    DifferenceVisualizer,
    GradientVisualizer,
    HeatmapVisualizer,
    IsoLineVisualizer,
    PathLossVisualizer,
    RoomMatrixVisualizer,
    ShadowVisualizer,
    SpatialGridVisualizer,
    Surface3DVisualizer,
    TemporalSummaryVisualizer,
)

app = typer.Typer(help="WiFi signal analysis for Valetudo .vwm files.")

_DEFAULT_CACHE_DIR = Path(__file__).parent.parent / ".cache" / "vwm-analysis"


# ─── Helpers ──────────────────────────────────────────────────────────────────


def _file_hash(filepath: str) -> str:
    """Compute SHA-256 hash of file content (used as diskcache key component)."""
    sha = hashlib.sha256()
    with open(filepath, "rb") as fh:
        for chunk in iter(lambda: fh.read(65_536), b""):
            sha.update(chunk)
    return sha.hexdigest()


def _parse_ap_position(raw: Optional[str]) -> Optional[tuple[float, float]]:
    if not raw:
        return None
    try:
        x, y = raw.split(",")
        return (float(x), float(y))
    except (ValueError, IndexError):
        raise typer.BadParameter(
            f"Expected 'x,y', got: '{raw}'", param_hint="--ap-position"
        )


def _safe_label(label: str) -> str:
    return label.replace(" ", "_").replace(":", "-")


def _is_significant(result) -> bool:
    return result.filter_info["total_after"] > 1 and result.transform.hits > 3


def _unique_labels(filepaths: list[str]) -> list[str]:
    """Derive unique labels from filenames; append index only on collisions."""
    raw = [VwmLoader.extract_timestamp(fp) for fp in filepaths]
    counts = Counter(raw)
    seen: dict[str, int] = {}
    labels = []
    for ts in raw:
        if counts[ts] > 1:
            idx = seen.get(ts, 0)
            seen[ts] = idx + 1
            labels.append(f"{ts}_{idx:02d}")
        else:
            labels.append(ts)
    return labels


# ─── Loading (diskcache) ──────────────────────────────────────────────────────


def _load_results(
    filepaths: list[str],
    cache_dir: Optional[Path],
) -> list:
    """Load and analyze .vwm files, caching results in diskcache.

    Cache key = SHA-256(file bytes) + ":" + label.
    Pass ``cache_dir=None`` to bypass the cache entirely.
    """
    analyzer = DocumentAnalyzer()
    labels = _unique_labels(filepaths)
    results: list = []
    n_errors = n_cached = 0

    # Open cache once for the entire batch (or use None sentinel)
    cache: Optional[diskcache.Cache] = (
        diskcache.Cache(str(cache_dir)) if cache_dir is not None else None
    )
    try:
        for fp, label in tqdm(
            zip(filepaths, labels),
            total=len(filepaths),
            desc="Loading",
            unit="file",
        ):
            try:
                # Build key only when cache is active
                key = f"{_file_hash(fp)}:{label}" if cache is not None else None
                if cache is not None and key in cache:
                    results.append(cache[key])
                    n_cached += 1
                    continue
                result = analyzer.analyze(VwmLoader.load(fp), label)
                if cache is not None:
                    cache[key] = result  # type: ignore[index]
                results.append(result)
            except Exception as exc:
                n_errors += 1
                logger.error(f"Failed to load {fp}: {exc}")
    finally:
        if cache is not None:
            cache.close()

    n_sig = sum(1 for r in results if _is_significant(r))
    err_str = f"{n_errors} failed  |  " if n_errors else ""
    cache_str = f"  |  {n_cached} from cache" if n_cached else ""
    print(
        f"  {err_str}Loaded {len(results)}/{len(filepaths)}"
        f"  |  {n_sig} significant  |  {len(results) - n_sig} skipped"
        f"{cache_str}"
    )
    return results


# ─── CSV export (pandas) ──────────────────────────────────────────────────────


def _export_dataframes(results: list, output_dir: Path) -> None:
    """Export overall and per-room statistics as CSV files via pandas."""
    import pandas as pd

    # --- overall_stats.csv: one row per scan ---
    df_overall = pd.DataFrame(
        [
            {
                "label": res.label,
                "count": res.overall_stats.get("count", 0),
                "mean_dbm": res.overall_stats.get("mean"),
                "median_dbm": res.overall_stats.get("median"),
                "std_dbm": res.overall_stats.get("std"),
                "min_dbm": res.overall_stats.get("min"),
                "max_dbm": res.overall_stats.get("max"),
                "p10_dbm": res.overall_stats.get("p10"),
                "p90_dbm": res.overall_stats.get("p90"),
            }
            for res in results
        ]
    )
    p_overall = output_dir / "overall_stats.csv"
    df_overall.to_csv(p_overall, index=False)

    # --- room_stats.csv: long format, one row per (scan, room) ---
    room_rows = [
        {
            "label": res.label,
            "room": stats["name"],
            "segment_id": seg_id,
            "count": stats.get("count", 0),
            "median_dbm": stats.get("median"),
            "mean_dbm": stats.get("mean"),
            "std_dbm": stats.get("std"),
            "min_dbm": stats.get("min"),
            "max_dbm": stats.get("max"),
        }
        for res in results
        for seg_id, stats in res.room_stats.items()
        if seg_id != "_unassigned"
    ]
    p_rooms = output_dir / "room_stats.csv"
    pd.DataFrame(room_rows).to_csv(p_rooms, index=False)

    print(f"  \U0001f4ca CSV \u2192 {p_overall.name}, {p_rooms.name}")


# ─── Rendering ────────────────────────────────────────────────────────────────


def _render_one(res, viz, path: Path) -> None:
    """Render one visualization – top-level so joblib can pickle it."""
    try:
        viz.render(res, str(path))
    except Exception as exc:
        print(f"  ! [{viz.name}, {res.label}]: {exc}", file=sys.stderr)


def _render_aggregate(
    significant: list,
    output_dir: Path,
    ap_position,
    no_gif: bool,
) -> int:
    """Render 3-5 aggregate output files. Returns count of files written."""
    tasks: list[tuple[str, object, list]] = [
        ("spatial_grid.png", SpatialGridVisualizer(), [significant]),
        ("room_matrix.png", RoomMatrixVisualizer(), [significant]),
        ("temporal_signal.png", TemporalSummaryVisualizer(), [significant]),
    ]
    if len(significant) >= 2:
        tasks.append(
            (
                "diff_first_last.png",
                DifferenceVisualizer(),
                [significant[0], significant[-1]],
            )
        )
    if not no_gif and len(significant) >= 2:
        tasks.append(("signal_animation.gif", AnimationVisualizer(), [significant]))

    for filename, viz, args in tqdm(tasks, desc="Rendering", unit="plot"):
        path = output_dir / filename
        try:
            viz.render(*args, str(path))
            logger.debug(f"Saved: {path.name}")
        except Exception as exc:
            logger.error(f"Render failed [{filename}]: {exc}")

    return len(tasks)


def _render_per_scan(
    significant: list,
    output_dir: Path,
    ap_position,
    no_3d: bool,
) -> int:
    """Render per-scan detail plots in parallel via joblib (thread pool).

    Thread pool avoids pickling large SegmentMap pixel-sets;
    scipy/numpy release the GIL for most hot paths.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    per_scan_viz = [
        HeatmapVisualizer(),
        IsoLineVisualizer(),
        GradientVisualizer(),
        DeadZoneVisualizer(),
        BandwidthVisualizer(),
        CoverageSummaryVisualizer(),
        ShadowVisualizer(ap_position),
        PathLossVisualizer(ap_position),
        *([] if no_3d else [Surface3DVisualizer()]),
    ]
    tasks = [
        (res, viz, output_dir / f"{viz.name}_{i:02d}_{_safe_label(res.label)}.png")
        for i, res in enumerate(significant)
        if res.raw_points
        for viz in per_scan_viz
    ]

    # return_as="generator" lets tqdm track completion, not just submission
    completed = Parallel(n_jobs=-1, prefer="threads", return_as="generator")(
        delayed(_render_one)(res, viz, path) for res, viz, path in tasks
    )
    for _ in tqdm(completed, total=len(tasks), desc="Per-scan plots", unit="plot"):
        pass

    return len(tasks)


# ─── CLI entry point ──────────────────────────────────────────────────────────


@app.command()
def main(
    files: Annotated[
        list[Path], typer.Argument(help="One or more .vwm files to analyze")
    ],
    output: Annotated[
        Path, typer.Option("-o", "--output", help="Output directory")
    ] = Path("vwm_output"),
    threshold: Annotated[
        float, typer.Option(help="Good-signal threshold in dBm")
    ] = SIGNAL_GOOD_THRESHOLD,
    ap_position: Annotated[
        Optional[str], typer.Option(help="AP position as 'x,y'")
    ] = None,
    no_gif: Annotated[bool, typer.Option("--no-gif", help="Skip animated GIF")] = False,
    per_scan: Annotated[
        bool, typer.Option("--per-scan", help="Write per-scan detail plots (parallel)")
    ] = False,
    no_3d: Annotated[
        bool, typer.Option("--no-3d", help="Skip 3-D surface plots")
    ] = False,
    verbose: Annotated[
        bool, typer.Option("-v", "--verbose", help="Enable DEBUG logging")
    ] = False,
    export_csv: Annotated[
        bool, typer.Option("--export-csv", help="Export stats as CSV via pandas")
    ] = False,
    cache_dir: Annotated[
        Path, typer.Option(help="Diskcache directory for result caching")
    ] = _DEFAULT_CACHE_DIR.relative_to(os.getcwd()),
    no_cache: Annotated[
        bool, typer.Option("--no-cache", help="Disable the result cache")
    ] = False,
) -> None:
    logger.remove()
    logger.add(
        sys.stderr,
        level="DEBUG" if verbose else "WARNING",
        format=(
            "<green>{time:HH:mm:ss}</green> | <level>{level:<7}</level> | {message}"
        ),
    )

    filepaths = sorted(str(f) for f in files)
    ap_pos = _parse_ap_position(ap_position)
    effective_cache = None if no_cache else cache_dir

    print(
        f"VWM Analysis  |  {len(filepaths)} file(s)"
        f"  |  Output: {output}"
        f"  |  Threshold: {threshold} dBm"
        + (f"  |  AP: {ap_pos}" if ap_pos else "")
        + (f"  |  Cache: {effective_cache}" if effective_cache else "  |  Cache: off")
    )
    print()

    results = _load_results(filepaths, effective_cache)
    if not results:
        print("No data loaded.")
        raise typer.Exit(code=1)

    significant = [r for r in results if _is_significant(r)]
    reporter = ReportPrinter(threshold)

    if significant:
        reporter.print_report(significant)
        reporter.print_coverage_table(significant)
        reporter.print_pass_fail_summary(significant)
    else:
        print("\n  ! No significant scans found (need total_after > 1 and hits > 3).")

    print(f"\n{'=' * 80}")
    print("  VISUALIZATIONS")
    print(f"{'=' * 80}\n")
    output.mkdir(parents=True, exist_ok=True)

    n = _render_aggregate(significant, output, ap_pos, no_gif)
    print(f"\n  {n} aggregate file(s) \u2192 {output.resolve()}")

    if per_scan:
        per_scan_dir = output / "per_scan"
        n_ps = _render_per_scan(significant, per_scan_dir, ap_pos, no_3d)
        print(f"  {n_ps} per-scan detail file(s) \u2192 {per_scan_dir}")

    if export_csv:
        _export_dataframes(results, output)


if __name__ == "__main__":
    app()
