# vwm/reporting.py
"""Console reporting: compact statistics and temporal analysis (Rich-powered)."""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .config import SIGNAL_GOOD_THRESHOLD
from .coverage import CoverageAnalyzer
from .grid import SignalGrid
from .signal_models import BandwidthEstimator, SignalGrade
from .temporal import TemporalAnalyzer

_console = Console()


def _sig_color(signal: float, threshold: float) -> str:
    """Map signal strength to a Rich color name."""
    if signal >= threshold:
        return "green"
    elif signal >= threshold - 10.0:
        return "yellow"
    return "red"


class ReportPrinter:
    """Render analysis output to stdout using Rich tables and panels."""

    def __init__(self, threshold: float = SIGNAL_GOOD_THRESHOLD) -> None:
        self.threshold = threshold
        self._temporal = TemporalAnalyzer()
        self._coverage = CoverageAnalyzer()

    # ─── Main report ──────────────────────────────────────────────────────────

    def print_report(self, results: list) -> None:
        """Compact overview: scan table + room-over-time + temporal."""
        _console.print(
            Panel(
                f"[bold white]WIFI SIGNAL ANALYSIS[/bold white]  \u2013  "
                f"[cyan]{len(results)}[/cyan] significant scan(s)",
                style="bold blue",
            )
        )
        self._print_scan_overview(results)
        if len(results) > 1:
            self._print_room_time_table(results)
            self._print_temporal_summary(results)

    def _print_scan_overview(self, results: list) -> None:
        table = Table(title="Scan Overview", header_style="bold cyan", show_lines=False)
        table.add_column("#", justify="right", style="dim", width=4)
        table.add_column("Timestamp", width=28)
        table.add_column("N", justify="right", width=5)
        table.add_column("Med", justify="right", width=7)
        table.add_column("Min", justify="right", width=7)
        table.add_column("Max", justify="right", width=7)
        table.add_column("Std", justify="right", width=5)
        table.add_column("~Mbps", justify="right", width=7)
        table.add_column("Grade", justify="center", width=6)

        for i, res in enumerate(results):
            ov = res.overall_stats
            if not ov:
                table.add_row(
                    str(i),
                    res.label[:28],
                    "\u2013",
                    "\u2013",
                    "\u2013",
                    "\u2013",
                    "\u2013",
                    "\u2013",
                    "\u2013",
                )
                continue
            grade = SignalGrade.letter(ov["median"])
            bw = BandwidthEstimator.estimate(ov["median"])
            color = _sig_color(ov["median"], self.threshold)
            table.add_row(
                str(i),
                res.label[:28],
                str(ov["count"]),
                Text(f"{ov['median']:.1f}", style=color),
                f"{ov['min']:.1f}",
                f"{ov['max']:.1f}",
                f"{ov['std']:.1f}",
                f"{bw:.0f}",
                Text(grade, style=f"bold {color}"),
            )
        _console.print(table)

    def _print_room_time_table(self, results: list) -> None:
        all_rooms: dict[str, str] = {
            sid: st["name"]
            for r in results
            for sid, st in r.room_stats.items()
            if sid != "_unassigned"
        }
        if not all_rooms:
            _console.print("[dim](no room assignments available)[/dim]")
            return

        room_ids = sorted(all_rooms.keys())
        table = Table(
            title="Room Signal Over Time  (median dBm)",
            header_style="bold cyan",
            show_lines=False,
        )
        table.add_column("#", justify="right", style="dim", width=4)
        table.add_column("Timestamp", width=28)
        table.add_column("Overall", justify="right", width=8)
        for sid in room_ids:
            col_name = all_rooms[sid][:12]
            table.add_column(col_name, justify="right", width=max(len(col_name) + 1, 7))

        for i, res in enumerate(results):
            ov = res.overall_stats
            med_str = f"{ov['median']:.1f}" if ov else "\u2013"
            cells: list = [str(i), res.label[:28], med_str]
            for sid in room_ids:
                if sid in res.room_stats:
                    val = res.room_stats[sid]["median"]
                    color = _sig_color(val, self.threshold)
                    flag = "!" if val < self.threshold else " "
                    cells.append(Text(f"{val:.1f}{flag}", style=color))
                else:
                    cells.append("\u2013")
            table.add_row(*cells)

        _console.print(table)
        _console.print(f"[dim]! = below threshold ({self.threshold:.0f} dBm)[/dim]")

    def _print_temporal_summary(self, results: list) -> None:
        drift = self._temporal.drift_analysis(results)
        stability = self._temporal.stability_scores(results)
        anomalies = self._temporal.detect_anomalies(results)

        lines: list[str] = []

        if "overall" in drift:
            ov = drift["overall"]
            tc = (
                "red"
                if ov["trend"] == "degrading"
                else "green"
                if ov["trend"] == "improving"
                else "yellow"
            )
            lines.append(
                f"Trend: [{tc}]{ov['trend'].upper()}[/{tc}]  "
                f"slope={ov['slope_db_per_scan']:+.2f} dB/scan  "
                f"R\u00b2={ov['r_squared']:.2f}  p={ov['p_value']:.4f}"
            )

        if stability:
            parts = []
            for _, info in sorted(
                stability.items(), key=lambda x: x[1]["std_over_time"]
            ):
                rc = (
                    "green"
                    if info["rating"] == "stable"
                    else "yellow"
                    if info["rating"] == "moderate"
                    else "red"
                )
                sym = (
                    "ok"
                    if info["rating"] == "stable"
                    else "~"
                    if info["rating"] == "moderate"
                    else "!"
                )
                parts.append(
                    f"{info['name']} \u03c3={info['std_over_time']:.1f}"
                    f"[{rc}]({sym})[/{rc}]"
                )
            lines.append("Stability: " + " | ".join(parts))

        if anomalies:
            lines.append(f"[bold red]Anomalies ({len(anomalies)}):[/bold red]")
            for a in anomalies:
                dc = "green" if a["direction"] == "above" else "red"
                lines.append(
                    f"  [scan {a['index']:02d}] {a['label'][:26]}  "
                    f"mean={a['mean_signal']:.1f} dBm  z={a['z_score']:.1f}  "
                    f"[{dc}]{a['direction']}[/{dc}]"
                )

        if lines:
            _console.print(
                Panel("\n".join(lines), title="Temporal Analysis", style="dim")
            )

    # ─── Coverage table ───────────────────────────────────────────────────────

    def print_coverage_table(self, results: list) -> None:
        table = Table(
            title="Coverage Summary", header_style="bold cyan", show_lines=False
        )
        table.add_column("#", justify="right", style="dim", width=4)
        table.add_column("Timestamp", width=28)
        table.add_column("Good%", justify="right", width=7)
        table.add_column("Mod%", justify="right", width=6)
        table.add_column("Mean", justify="right", width=7)
        table.add_column("Interpolation", width=24)

        for i, res in enumerate(results):
            label_disp = res.label[:28]
            if not res.raw_points or len(res.raw_points) < 3:
                table.add_row(
                    str(i), label_disp, "\u2013", "\u2013", "\u2013", "(too few points)"
                )
                continue
            try:
                grid = SignalGrid.from_result(res)
            except (ValueError, IndexError):
                table.add_row(
                    str(i), label_disp, "\u2013", "\u2013", "\u2013", "(grid error)"
                )
                continue

            cov = self._coverage.coverage_stats(grid)
            if cov["total_pixels"] == 0:
                continue

            n = len(res.raw_points)
            interp_str = (
                f"\u26a0 {grid.interp_method} (N={n})"
                if grid.interp_method != "linear+nearest"
                else grid.interp_method
            )
            good_pct = cov["good"]["pct"]
            gc = "green" if good_pct >= 80 else "yellow" if good_pct >= 50 else "red"
            table.add_row(
                str(i),
                label_disp,
                Text(f"{good_pct:.1f}", style=gc),
                f"{cov['moderate']['pct']:.1f}",
                f"{cov['mean_signal']:.1f}",
                interp_str,
            )
        _console.print(table)

    # ─── Pass/fail summary ────────────────────────────────────────────────────

    def print_pass_fail_summary(self, results: list) -> None:
        all_rooms: dict[str, str] = {}
        failures: list[tuple] = []
        room_worst: dict[str, tuple] = {}

        for i, res in enumerate(results):
            for seg_id, stats in res.room_stats.items():
                if seg_id == "_unassigned":
                    continue
                all_rooms[seg_id] = stats["name"]
                med = stats["median"]
                if med < self.threshold:
                    failures.append((i, res.label, stats["name"], med))
                if seg_id not in room_worst or stats["min"] < room_worst[seg_id][0]:
                    room_worst[seg_id] = (stats["min"], res.label, i)

        if not all_rooms:
            _console.print("[dim](no room assignments)[/dim]")
            return

        n_total = sum(
            sum(1 for s in res.room_stats if s != "_unassigned") for res in results
        )
        title = f"Pass/Fail  (threshold: {self.threshold:.0f} dBm)"

        if not failures:
            _console.print(
                Panel(
                    f"[bold green]\u2705 All {n_total} room/scan combinations pass."
                    "[/bold green]",
                    title=title,
                    style="green",
                )
            )
        else:
            table = Table(title=title, header_style="bold red", show_lines=False)
            table.add_column("Scan", justify="right", width=6)
            table.add_column("Timestamp", width=26)
            table.add_column("Room", width=18)
            table.add_column("Median", justify="right", width=10)

            for scan_idx, label, room, med in sorted(failures, key=lambda x: x[3])[:10]:
                table.add_row(
                    f"[{scan_idx:02d}]",
                    label[:24],
                    room,
                    Text(f"{med:.1f} dBm", style="bold red"),
                )
            if len(failures) > 10:
                table.add_row("...", f"and {len(failures) - 10} more", "", "")
            _console.print(table)

        if room_worst:
            wt = Table(
                title="Worst Signal per Room  (all scans)",
                header_style="bold cyan",
                show_lines=False,
            )
            wt.add_column("Room", width=18)
            wt.add_column("Min dBm", justify="right", width=9)
            wt.add_column("Scan", width=32)
            wt.add_column("", width=2)

            for seg_id in sorted(room_worst.keys()):
                name = all_rooms[seg_id]
                worst_sig, worst_label, worst_idx = room_worst[seg_id]
                flag = (
                    Text("\u26a0", style="bold yellow")
                    if worst_sig < self.threshold
                    else ""
                )
                color = "red" if worst_sig < self.threshold else "green"
                wt.add_row(
                    name,
                    Text(f"{worst_sig:.1f}", style=color),
                    f"[scan {worst_idx:02d}] {worst_label[:26]}",
                    flag,
                )
            _console.print(wt)
