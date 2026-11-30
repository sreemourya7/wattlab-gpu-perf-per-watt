"""The report: turn a results folder into a page a person can read.

Big picture
    Parts 1 to 4 produce numbers in JSON files and raw power traces in CSV
    files. This part reads them back and writes one Markdown page with tables,
    charts and a short list of findings. Nothing new is measured here: every
    figure in the report is recomputed from the saved files, so the report can
    be regenerated at any time and always matches the data.

        wattlab report results/suite-<time>

    writes  report.md  and a  charts/  folder next to the results.
"""

from __future__ import annotations

import json
import statistics
from datetime import datetime
from pathlib import Path

from wattlab.meter import SavedBenchmark, load_benchmarks
from wattlab.sampler import PowerTrace
from wattlab.workload import efficiency_unit

# Chart colours and inks (light surface). Marks use the series colours; all text
# uses the two inks, never a series colour.
SERIES_1 = "#257de0"
SERIES_2 = "#f47230"
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SURFACE = "#ffffff"


def fmt(value: float | None, digits: int = 3) -> str:
    """A number with a sensible count of significant digits, or a dash when missing."""
    if value is None:
        return "–"
    if value == 0:
        return "0"
    magnitude = abs(value)
    if magnitude >= 1000:
        return f"{value:,.0f}"
    if magnitude >= 100:
        return f"{value:.{max(digits - 3, 0)}f}"
    return f"{value:.{digits}g}"


def pct(value: float | None, digits: int = 1) -> str:
    return "–" if value is None else f"{value:.{digits}f}%"


def table(headers: list[str], rows: list[list[str]], align: str | None = None) -> str:
    """A Markdown table. align is one letter per column: l or r."""
    align = align or "l" * len(headers)
    rule = ["---:" if a == "r" else "---" for a in align]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(rule) + " |"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Reading the results back
# ---------------------------------------------------------------------------

class Entry:
    """One workload's saved results, with the figures the report needs worked out once."""

    def __init__(self, bench: SavedBenchmark) -> None:
        self.bench = bench
        self.result = bench.result
        workload = self.result["workload"]
        self.name: str = workload["name"]
        self.metric_name: str = workload["metric_name"]
        self.metric_kind: str = workload["metric_kind"]
        self.unit = efficiency_unit(self.metric_name, self.metric_kind)
        self.domain: str = self.result.get("meta", {}).get("domain", "")
        self.description: str = self.result.get("meta", {}).get("description", "")
        self.timing_only: bool = bool(self.result.get("timing_only"))
        self.runs = bench.measured_runs()
        self.summary = self.result["summary"]
        comparison_file = bench.folder / "comparison.json"
        self.comparison: dict | None = json.loads(comparison_file.read_text()) if comparison_file.exists() else None

    def stat(self, key: str, field: str = "mean") -> float | None:
        return self.summary.get(key, {}).get(field)

    def wall(self, key: str, field: str = "mean") -> float | None:
        if not self.comparison:
            return None
        return self.comparison["summary"].get(key, {}).get(field)

    @property
    def best_efficiency(self) -> float | None:
        """Efficiency from the GPU sensor if there is one, otherwise from the wall meter."""
        return self.stat("efficiency") if not self.timing_only else self.wall("system_efficiency")

    @property
    def idle_share(self) -> float | None:
        mean = self.stat("mean_watts")
        if self.timing_only or not mean:
            return None
        return 100.0 * self.result["idle_watts"] / mean

    def spread_values(self) -> list[float]:
        """Per-run efficiency (or score, without a sensor) as percent away from the mean."""
        if self.timing_only:
            values = [r["metric_value"] for r in self.runs]
        else:
            values = [r["efficiency"] for r in self.runs if r["efficiency"] is not None]
        if not values:
            return []
        mean = statistics.fmean(values)
        return [100.0 * (v / mean - 1.0) for v in values] if mean else []

    def representative_run(self) -> dict | None:
        """The run whose efficiency is the median: a typical one, not the best or worst."""
        candidates = [r for r in self.runs if r.get("trace_file")]
        if not candidates:
            return None
        key = "metric_value" if self.timing_only else "efficiency"
        ordered = sorted(candidates, key=lambda r: r[key] or 0.0)
        return ordered[len(ordered) // 2]


def head_to_head_groups(entries: list[Entry]) -> list[list[Entry]]:
    """Workloads that report the same metric can be compared directly. Group them."""
    groups: dict[tuple[str, str], list[Entry]] = {}
    for entry in entries:
        if entry.best_efficiency is not None:
            groups.setdefault((entry.metric_name, entry.metric_kind), []).append(entry)
    return [
        sorted(group, key=lambda e: e.best_efficiency or 0.0, reverse=True)
        for group in groups.values()
        if len(group) >= 2
    ]


# ---------------------------------------------------------------------------
# Findings: sentences worked out from the numbers
# ---------------------------------------------------------------------------

def findings(entries: list[Entry], suite_comparison: dict | None) -> list[str]:
    lines: list[str] = []

    for group in head_to_head_groups(entries):
        best, rest = group[0], group[1:]
        for other in rest:
            ratio = best.best_efficiency / other.best_efficiency
            lines.append(
                f"**{best.name}** delivered {fmt(ratio)}× the {best.unit} of **{other.name}** "
                f"({fmt(best.best_efficiency)} against {fmt(other.best_efficiency)})."
            )

    shares = [(e, e.wall("sensor_share_of_wall_delta")) for e in entries]
    shares = [(e, s) for e, s in shares if s is not None]
    if shares:
        low = min(shares, key=lambda pair: pair[1])
        high = max(shares, key=lambda pair: pair[1])
        if len(shares) == 1 or abs(high[1] - low[1]) < 0.005:
            lines.append(
                f"The GPU's own sensor accounted for {pct(100 * low[1])} of the extra power seen at the wall "
                f"when the workload started. The rest is other parts of the machine and power-adapter loss."
            )
        else:
            lines.append(
                f"The GPU's own sensor accounted for between {pct(100 * low[1])} ({low[0].name}) and "
                f"{pct(100 * high[1])} ({high[0].name}) of the extra power seen at the wall. "
                f"The rest is other parts of the machine and power-adapter loss."
            )

    fit = (suite_comparison or {}).get("wall_vs_sensor_fit")
    if fit:
        line = (
            f"Across {fit['n']} runs, each extra watt reported by the GPU sensor appeared as "
            f"{fit['slope']:.2f} W at the wall (R² = {fit['r_squared']:.3f})."
        )
        low, high = fit.get("sensor_min_watts"), fit.get("sensor_max_watts")
        if low is not None and high and (high - low) < 0.25 * high:
            # A line through points that sit close together can tilt a lot from a little noise.
            line += (
                f" The runs span a narrow range of GPU power ({fmt(low)} to {fmt(high)} W above idle), "
                "so treat this slope as rough."
            )
        lines.append(line)

    with_idle = [e for e in entries if e.idle_share is not None]
    if with_idle:
        worst = max(with_idle, key=lambda e: e.idle_share)
        ranking = ", the largest share of any workload" if len(with_idle) > 1 else ""
        lines.append(
            f"Idle power was {pct(worst.idle_share, 0)} of the power drawn during **{worst.name}**{ranking}. "
            f"Its efficiency above idle is {fmt(worst.stat('efficiency_net'))} {worst.unit}, "
            f"against {fmt(worst.stat('efficiency'))} overall."
        )

    cvs = [(e, e.stat("efficiency", "cv_percent") if not e.timing_only else e.stat(e.metric_name, "cv_percent"))
           for e in entries]
    cvs = [(e, cv) for e, cv in cvs if cv is not None]
    if cvs:
        worst_entry, worst_cv = max(cvs, key=lambda pair: pair[1])
        what = "efficiency" if not worst_entry.timing_only else "score"
        lines.append(
            f"Run-to-run spread in {what} was at most {pct(worst_cv)} (coefficient of variation, **{worst_entry.name}**)."
        )
    return lines


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def _pyplot():
    """Load the charting library, or return None if it is not installed."""
    try:
        import matplotlib

        matplotlib.use("Agg")  # draw to files; no window needed
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 10,
        "text.color": INK,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK_SECONDARY,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "grid.linestyle": "-",
        "xtick.color": INK_SECONDARY,
        "ytick.color": INK_SECONDARY,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
    })
    return plt


def chart_traces(plt, entries: list[Entry], path: Path) -> bool:
    """Power over time for one typical run of each workload, measured section shaded."""
    panels = []
    for entry in entries:
        run = entry.representative_run()
        if entry.timing_only or run is None or not (entry.bench.folder / run["trace_file"]).exists():
            continue
        panels.append((entry, run, PowerTrace.from_csv(entry.bench.folder / run["trace_file"])))
    if not panels:
        return False

    fig, axes = plt.subplots(len(panels), 1, figsize=(8.0, 2.1 * len(panels) + 0.5), sharey=True, squeeze=False)
    for ax, (entry, run, trace) in zip(axes[:, 0], panels):
        times = [s.t for s in trace.samples]
        watts = [s.watts for s in trace.samples]
        ax.axvspan(run["window_start_s"], run["window_end_s"], color=SERIES_1, alpha=0.10, linewidth=0)
        ax.plot(times, watts, color=SERIES_1, linewidth=2, solid_capstyle="round", solid_joinstyle="round")
        idle = entry.result["idle_watts"]
        ax.axhline(idle, color=AXIS, linewidth=1)
        ax.set_xlim(times[0], times[-1])
        ax.text(
            1.0, 1.03, f"measured section (shaded): mean {fmt(run['mean_watts'])} W   ·   idle line: {fmt(idle)} W",
            transform=ax.transAxes, ha="right", va="bottom", color=INK_SECONDARY, fontsize=9,
        )
        ax.set_title(entry.name)
        ax.set_ylabel("GPU power (W)")
        ax.grid(axis="x", visible=False)
    axes[-1, 0].set_xlabel("Time since the workload was launched (s)")
    axes[0, 0].set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def chart_spread(plt, entries: list[Entry], path: Path) -> bool:
    """Each run as a dot: how far its result sat from that workload's mean."""
    rows = [(entry, entry.spread_values()) for entry in entries]
    rows = [(entry, values) for entry, values in rows if len(values) >= 2]
    if not rows:
        return False

    fig, ax = plt.subplots(figsize=(8.0, 0.55 * len(rows) + 1.3))
    limit = max(max(abs(v) for v in values) for _, values in rows)
    limit = max(limit * 1.25, 1.0)
    ax.axvline(0, color=AXIS, linewidth=1)
    for row, (entry, values) in enumerate(rows):
        ax.scatter(values, [row] * len(values), s=70, color=SERIES_1, edgecolors=SURFACE, linewidths=2, zorder=3)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([entry.name for entry, _ in rows], color=INK)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlim(-limit, limit)
    ax.set_xlabel("Difference from the workload's mean (%)")
    ax.set_title("Run-to-run spread: one dot per measured run")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def chart_head_to_head(plt, groups: list[list[Entry]], path: Path) -> bool:
    """Workloads that share a metric, ranked by efficiency."""
    if not groups:
        return False
    heights = [0.42 * len(group) + 1.0 for group in groups]
    fig, axes = plt.subplots(
        len(groups), 1, figsize=(8.0, sum(heights)), squeeze=False, gridspec_kw={"height_ratios": heights}
    )
    for ax, group in zip(axes[:, 0], groups):
        values = [entry.best_efficiency for entry in group]
        positions = range(len(group))
        ax.barh(positions, values, height=0.34, color=SERIES_1)
        for position, value in zip(positions, values):
            ax.annotate(fmt(value), xy=(value, position), xytext=(5, 0), textcoords="offset points",
                        ha="left", va="center", color=INK, fontsize=9)
        ax.set_yticks(list(positions))
        ax.set_yticklabels([entry.name for entry in group], color=INK)
        ax.set_ylim(len(group) - 0.5, -0.5)
        ax.set_xlim(0, max(values) * 1.15)
        ax.set_title(f"Efficiency in {group[0].unit} (higher is better)")
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def chart_wall_vs_sensor(plt, entries: list[Entry], suite_comparison: dict | None, path: Path) -> bool:
    """One dot per run: the rise the GPU sensor reported against the rise the wall meter saw."""
    points = []
    for entry in entries:
        if not entry.comparison:
            continue
        runs = [r for r in entry.comparison["runs"] if r.get("sensor_delta_watts") is not None]
        if runs:
            points.append((entry, [r["sensor_delta_watts"] for r in runs], [r["wall_delta_watts"] for r in runs]))
    if not points:
        return False

    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    top = max(max(xs + ys) for _, xs, ys in points) * 1.15
    ax.plot([0, top], [0, top], color=AXIS, linewidth=2, label="Wall rise = sensor rise")
    fit = (suite_comparison or {}).get("wall_vs_sensor_fit")
    if fit:
        ax.plot([0, top], [fit["intercept"], fit["intercept"] + fit["slope"] * top], color=SERIES_2, linewidth=2,
                label=f"Best-fit line (slope {fit['slope']:.2f})")
    centres = [(statistics.fmean(xs), statistics.fmean(ys)) for _, xs, ys in points]
    # Name each cluster only if the names will not sit on top of each other.
    # When they would, the table beside the chart says which workload is which.
    apart = all(
        abs(a[1] - b[1]) > 0.06 * top or abs(a[0] - b[0]) > 0.30 * top
        for i, a in enumerate(centres) for b in centres[i + 1:]
    )
    for index, (entry, xs, ys) in enumerate(points):
        ax.scatter(xs, ys, s=70, color=SERIES_1, edgecolors=SURFACE, linewidths=2, zorder=3,
                   label="One measured run" if index == 0 else None)
        if apart and len(points) <= 6:
            ax.annotate(entry.name, xy=centres[index], xytext=(8, -4),
                        textcoords="offset points", ha="left", va="top", color=INK_SECONDARY, fontsize=9)
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    ax.set_xlabel("Rise reported by the GPU sensor (W)")
    ax.set_ylabel("Rise seen by the wall meter (W)")
    ax.set_title("GPU sensor against the wall meter")
    ax.legend(loc="upper left", frameon=False, labelcolor=INK_SECONDARY)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


# ---------------------------------------------------------------------------
# The page
# ---------------------------------------------------------------------------

METHOD = """\
Each workload was run as follows:

1. **Idle baseline.** GPU power is recorded with nothing running.
2. **Warm-up.** The workload runs once and the result is thrown away.
3. **Measured runs.** The workload runs several times with a pause between runs.
   It prints a line when its timed work begins and another when it ends, and only
   that section is measured. Loading a model or a scene is left out.
4. **Energy.** Power readings in the section are added up into joules (trapezoid rule).
5. **Efficiency.** Work done divided by energy used. For a speed metric this is the
   same as speed divided by average power, the usual "performance per watt".

Two efficiency figures are given. *Overall* counts all the power the GPU drew.
*Above idle* counts only the power the workload added to the idle baseline.

Where a wall meter was used, the meter's clock is first lined up with the PC's by
matching the shape of the two power curves. Only the **rise** from idle to busy is
compared, with a short guard left out at each end of every section. A wall meter
sees the whole machine and the power adapter's losses, so it bounds the GPU sensor
rather than proving it exact.
"""


def build_report(target: str | Path, out_dir: str | Path | None = None, title: str | None = None,
                 charts: bool = True) -> Path:
    """Write report.md (and charts) for a results folder. Returns the report's path."""
    target = Path(target)
    entries = [Entry(bench) for bench in load_benchmarks(target)]
    out_path = Path(out_dir) if out_dir else target
    out_path.mkdir(parents=True, exist_ok=True)

    suite_file = target / "suite.json"
    suite = json.loads(suite_file.read_text()) if suite_file.exists() else None
    suite_comparison_file = target / "suite-comparison.json"
    suite_comparison = json.loads(suite_comparison_file.read_text()) if suite_comparison_file.exists() else None
    first = entries[0].result
    system = (suite or first).get("system", {})
    any_comparison = any(e.comparison for e in entries)
    meter_info = next((e.comparison["meter"] for e in entries if e.comparison), None)

    simulated_sensor = bool(system.get("simulated"))
    simulated_meter = bool(meter_info and meter_info.get("simulated"))

    parts: list[str] = [f"# {title or 'GPU performance per watt: results'}", ""]
    if simulated_sensor or simulated_meter:
        what = " and ".join(
            name for name, flag in (("power sensor", simulated_sensor), ("wall meter", simulated_meter)) if flag
        )
        parts += [
            f"> **Simulated data.** The {what} in this report {'were' if ' and ' in what else 'was'} simulated. "
            "The numbers test the pipeline. They are not measurements of any hardware.",
            "",
        ]

    # --- what was measured on -------------------------------------------------
    started = (suite or first).get("started_at_utc", "")
    rows = [["GPU", str(system.get("gpu", first.get("sensor_name", "–")))]]
    if system.get("driver_version"):
        rows.append(["Driver", str(system["driver_version"])])
    if system.get("memory_total_mb"):
        rows.append(["GPU memory", f"{system['memory_total_mb']:,} MB"])
    if system.get("power_limit_watts"):
        rows.append(["GPU power limit", f"{fmt(system['power_limit_watts'])} W"])
    rows.append(["Power source", str(system.get("power_source", "–"))])
    if meter_info:
        detail = meter_info["source"] + (" (simulated)" if meter_info.get("simulated") else "")
        if meter_info.get("median_interval_s"):
            detail += f", one reading every {fmt(meter_info['median_interval_s'], 2)} s"
        rows.append(["Wall meter", detail])
    rows.append(["System", str((suite or first).get("platform", "–"))])
    if started:
        rows.append(["Started (UTC)", started.replace("T", " ").replace("+00:00", "")])
    parts += ["## Test system", "", table(["Item", "Value"], rows), ""]

    # --- findings ----------------------------------------------------------------
    found = findings(entries, suite_comparison)
    if found:
        parts += ["## Findings", ""] + [f"- {line}" for line in found] + [""]

    # --- main table ----------------------------------------------------------------
    rows = []
    for e in entries:
        score = f"{fmt(e.stat(e.metric_name))} {e.metric_name}"
        if e.timing_only:
            rows.append([e.name, e.domain or "–", str(len(e.runs)), score, "–", "–", "–", "–",
                         pct(e.stat(e.metric_name, "cv_percent"))])
        else:
            rows.append([
                e.name, e.domain or "–", str(len(e.runs)), score,
                f"{fmt(e.stat('mean_watts'))} W",
                f"{fmt(e.stat('energy_joules'))} J",
                f"{fmt(e.stat('efficiency'))} {e.unit}",
                f"{fmt(e.stat('efficiency_net'))}",
                pct(e.stat("efficiency", "cv_percent")),
            ])
    parts += [
        "## Results", "",
        table(
            ["Workload", "Domain", "Runs", "Score", "GPU power", "Energy per run", "Efficiency", "Above idle", "Spread (CV)"],
            rows, "llrrrrrrr",
        ),
        "",
        "Values are means over the measured runs. Spread is the run-to-run variation of the efficiency figure"
        + (" (of the score, where no GPU power sensor was available)." if any(e.timing_only for e in entries) else "."),
        "",
    ]

    plt = _pyplot() if charts else None
    chart_dir = out_path / "charts"
    if plt:
        chart_dir.mkdir(exist_ok=True)

    def add_chart(made: bool, file_name: str, alt: str) -> None:
        if made:
            parts.extend([f"![{alt}](charts/{file_name})", ""])

    groups = head_to_head_groups(entries)
    if groups:
        parts += ["## Head to head", "", "Workloads that report the same metric can be compared directly.", ""]
        for group in groups:
            best = group[0].best_efficiency
            rows = [
                [e.name, f"{fmt(e.stat(e.metric_name))}",
                 f"{fmt(e.stat('mean_watts'))} W" if not e.timing_only else f"{fmt(e.wall('wall_mean_watts'))} W (wall)",
                 fmt(e.best_efficiency), pct(100.0 * e.best_efficiency / best, 0)]
                for e in group
            ]
            parts += [
                table(["Workload", group[0].metric_name, "Power", group[0].unit, "Relative to best"], rows, "lrrrr"),
                "",
            ]
        if plt:
            add_chart(chart_head_to_head(plt, groups, chart_dir / "head-to-head.png"), "head-to-head.png",
                      "Bar chart of efficiency for workloads that share a metric")

    if any_comparison:
        parts += ["## GPU sensor against the wall meter", ""]
        if meter_info and "clock_offset_s" in meter_info:
            how = "worked out from the data" if meter_info.get("offset_method") == "auto" else "set by hand"
            line = f"Clock offset between meter and PC: {meter_info['clock_offset_s']:+.2f} s ({how}"
            if meter_info.get("offset_correlation") is not None:
                line += f", shape match {meter_info['offset_correlation']:.2f}"
            parts += [line + ").", ""]
        rows = []
        for e in entries:
            if not e.comparison:
                continue
            idle = e.comparison["idle"]
            share = e.wall("sensor_share_of_wall_delta")
            rows.append([
                e.name,
                f"{fmt(idle['wall_watts'])} W",
                f"{fmt(e.wall('wall_mean_watts'))} W",
                f"{fmt(e.wall('wall_delta_watts'))} W",
                f"{fmt(e.wall('sensor_delta_watts'))} W" if e.wall("sensor_delta_watts") is not None else "–",
                pct(100 * share) if share is not None else "–",
                f"{fmt(e.wall('system_efficiency'))} {e.unit}",
            ])
        parts += [
            table(
                ["Workload", "Wall, idle", "Wall, busy", "Rise at wall", "Rise at GPU sensor",
                 "Sensor share of rise", "Whole-system efficiency"],
                rows, "lrrrrrr",
            ),
            "",
        ]
        if plt:
            add_chart(chart_wall_vs_sensor(plt, entries, suite_comparison, chart_dir / "wall-vs-sensor.png"),
                      "wall-vs-sensor.png", "Scatter chart of the rise at the GPU sensor against the rise at the wall")

    if plt:
        section: list[str] = []
        if chart_spread(plt, entries, chart_dir / "spread.png"):
            section += ["![Dot chart of run-to-run spread for each workload](charts/spread.png)", ""]
        if chart_traces(plt, entries, chart_dir / "power-traces.png"):
            section += [
                "The typical (median) run of each workload. The shaded band is the measured section.", "",
                "![Line charts of GPU power over time for one run of each workload](charts/power-traces.png)", "",
            ]
        if section:
            parts += ["## Repeatability and power traces", ""] + section
    elif charts:
        parts += ["*Charts were skipped because matplotlib is not installed (`pip install matplotlib`).*", ""]

    # --- everything the tool was unsure about ----------------------------------------
    notes: list[str] = []
    for e in entries:
        notes += [f"**{e.name}:** {w}" for w in e.result.get("warnings", [])]
        if e.comparison:
            notes += [f"**{e.name}** (wall meter): {w}" for w in e.comparison.get("warnings", [])]
    if suite:
        notes += [
            f"**{w['name']}** did not run: {w['reason'].splitlines()[0]}"
            for w in suite["workloads"] if w["status"] != "ok"
        ]
    if notes:
        parts += ["## Measurement notes", "",
                  "Things the tool flagged while measuring. Read the results with these in mind.", ""]
        parts += [f"- {note}" for note in notes] + [""]

    parts += ["## Method", "", METHOD]
    parts += [
        "---", "",
        f"Generated by wattlab on {datetime.now().strftime('%Y-%m-%d %H:%M')} from the saved results in "
        f"`{target.name}/`. Every figure can be recomputed from the `result.json` and `*.trace.csv` files there.",
        "",
    ]

    report_path = out_path / "report.md"
    report_path.write_text("\n".join(parts), encoding="utf-8")
    return report_path
