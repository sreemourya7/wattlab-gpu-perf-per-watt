"""Ground truth: compare the GPU's own sensor with a meter at the wall socket.

Big picture
    Everything so far trusts the number the GPU reports about itself. This
    part checks it against something physical: a power meter between the
    wall socket and the computer.

    The two do not measure the same thing:

        GPU sensor   the graphics card only
        wall meter   the whole machine, plus what the power adapter loses as heat

    So we never compare the raw numbers. We compare how much each one RISES
    when the workload starts (busy minus idle). Whatever was already running
    at idle cancels out of both.

Steps
    1. Read the meter's log (a CSV file of time and watts).
    2. Line the two clocks up. The meter's clock and the PC's clock disagree by
       some seconds; we slide one against the other until the shapes match.
    3. For each measured run, take the meter's average over the same stretch of
       time, leaving out a short "guard" at each end where power is still
       stepping up or down and a slow meter has not caught up.
    4. Report the rise seen by each, and efficiency measured at the wall.
"""

from __future__ import annotations

import bisect
import csv
import json
import random
import statistics
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from wattlab.runner import efficiency
from wattlab.sampler import PowerTrace
from wattlab.stats import correlation, linear_fit, summarize


class MeterError(ValueError):
    """The meter log could not be read, or does not cover the benchmark."""


# ---------------------------------------------------------------------------
# The meter log
# ---------------------------------------------------------------------------

@dataclass
class MeterLog:
    """Readings from an external meter: time (Unix seconds, meter's clock) and watts."""

    times: list[float] = field(default_factory=list)
    watts: list[float] = field(default_factory=list)
    source: str = ""
    simulated: bool = False   # True for logs invented by `wattlab fake-meter`

    def __post_init__(self) -> None:
        if len(self.times) != len(self.watts):
            raise MeterError("the meter log has a different number of times and readings")
        order = sorted(range(len(self.times)), key=self.times.__getitem__)
        self.times = [self.times[i] for i in order]
        self.watts = [self.watts[i] for i in order]

    def median_interval_s(self) -> float:
        gaps = [b - a for a, b in zip(self.times, self.times[1:]) if b > a]
        return statistics.median(gaps) if gaps else 0.0

    def shifted(self, offset_s: float) -> "MeterLog":
        """The same log moved onto the PC's clock: pc_time = meter_time + offset."""
        return MeterLog([t + offset_s for t in self.times], list(self.watts), self.source, self.simulated)

    def watts_at(self, t: float) -> float:
        """Reading at any moment, on the straight line between the two nearest readings."""
        if not self.times:
            raise MeterError("the meter log is empty")
        if t <= self.times[0]:
            return self.watts[0]
        if t >= self.times[-1]:
            return self.watts[-1]
        i = bisect.bisect_right(self.times, t)
        t0, t1 = self.times[i - 1], self.times[i]
        if t1 == t0:
            return self.watts[i]
        share = (t - t0) / (t1 - t0)
        return self.watts[i - 1] + share * (self.watts[i] - self.watts[i - 1])

    def covers(self, t_start: float, t_end: float) -> bool:
        return bool(self.times) and self.times[0] <= t_start and t_end <= self.times[-1]

    def mean_watts(self, t_start: float, t_end: float) -> tuple[float, int]:
        """Time-weighted average between two moments, and how many readings fell inside."""
        if t_end <= t_start:
            return self.watts_at(t_start), 0
        lo = bisect.bisect_right(self.times, t_start)
        hi = bisect.bisect_left(self.times, t_end)
        points = [(t_start, self.watts_at(t_start))]
        points += [(self.times[i], self.watts[i]) for i in range(lo, hi)]
        points.append((t_end, self.watts_at(t_end)))
        energy = sum(0.5 * (wa + wb) * (tb - ta) for (ta, wa), (tb, wb) in zip(points, points[1:]))
        return energy / (t_end - t_start), hi - lo

    def to_csv(self, path: str | Path) -> None:
        with open(path, "w", newline="") as f:
            if self.simulated:
                f.write(SIMULATED_MARK + "\n")
            writer = csv.writer(f)
            writer.writerow(["timestamp", "power_w"])
            for t, w in zip(self.times, self.watts):
                writer.writerow([f"{t:.3f}", f"{w:.2f}"])


SIMULATED_MARK = "# simulated meter log made by wattlab fake-meter; not a measurement"
TIME_HINTS = ("time", "date", "stamp")
WATT_HINTS = ("watt", "power", "active")
COMMON_TIME_FORMATS = (
    "%Y-%m-%d %H:%M:%S",
    "%Y/%m/%d %H:%M:%S",
    "%m/%d/%Y %H:%M:%S",
    "%d/%m/%Y %H:%M:%S",
    "%m/%d/%Y %I:%M:%S %p",
    "%Y-%m-%d %H:%M",
)


def parse_time(text: str, time_format: str = "auto") -> float:
    """Turn one timestamp cell into Unix seconds. Times without a zone are local time."""
    text = text.strip()
    if time_format in ("unix", "elapsed"):
        value = float(text)
        return value / 1000.0 if time_format == "unix" and value > 1e11 else value  # milliseconds
    if time_format == "iso":
        return datetime.fromisoformat(text).timestamp()
    if time_format != "auto":
        return datetime.strptime(text, time_format).timestamp()

    try:
        value = float(text)
        return value / 1000.0 if value > 1e11 else value
    except ValueError:
        pass
    try:
        return datetime.fromisoformat(text).timestamp()
    except ValueError:
        pass
    for candidate in COMMON_TIME_FORMATS:
        try:
            return datetime.strptime(text, candidate).timestamp()
        except ValueError:
            continue
    raise ValueError(f"could not understand the time {text!r}")


def _pick_column(header: list[str] | None, wanted: str | None, hints: tuple[str, ...], fallback: int, what: str) -> int:
    if wanted is not None:
        if wanted.isdigit():
            return int(wanted)
        if header:
            lowered = [h.strip().lower() for h in header]
            if wanted.strip().lower() in lowered:
                return lowered.index(wanted.strip().lower())
        raise MeterError(f"the meter log has no {what} column named {wanted!r}; columns are: {header}")
    if header:
        for i, name in enumerate(header):
            if any(hint in name.lower() for hint in hints):
                return i
    return fallback


def load_meter_csv(
    path: str | Path,
    time_col: str | None = None,
    watts_col: str | None = None,
    time_format: str = "auto",
    start_unix: float | None = None,
    watts_scale: float = 1.0,
) -> MeterLog:
    """Read a meter's CSV log.

    time_col / watts_col   column name or number (0 = first). Guessed from the header if left out.
    time_format            auto, unix, iso, elapsed, or a strptime pattern like "%m/%d/%Y %H:%M:%S"
    start_unix             for "elapsed" logs: the Unix time of the first row
    watts_scale            multiply readings by this (0.001 if the log is in milliwatts)
    """
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError as exc:
        raise MeterError(f"meter log not found: {path}") from exc
    all_lines = text.splitlines()
    simulated = any(line.startswith("#") and "simulated" in line for line in all_lines[:5])
    lines = [line for line in all_lines if not line.startswith("#")]  # comment lines are not data
    first_line = lines[0] if lines else ""
    delimiter = max(",;\t", key=first_line.count)
    rows = [row for row in csv.reader(lines, delimiter=delimiter) if any(cell.strip() for cell in row)]
    if not rows:
        raise MeterError(f"{path} is empty")

    def is_number(cell: str) -> bool:
        try:
            float(cell)
            return True
        except ValueError:
            return False

    header = None if all(is_number(cell) for cell in rows[0] if cell.strip()) else rows[0]
    body = rows[1:] if header else rows
    t_index = _pick_column(header, time_col, TIME_HINTS, 0, "time")
    w_index = _pick_column(header, watts_col, WATT_HINTS, 1, "watts")
    if t_index == w_index:
        raise MeterError("the time and watts columns resolved to the same column; name them with --time-col/--watts-col")

    if time_format == "elapsed" and start_unix is None:
        raise MeterError("an 'elapsed' meter log needs --meter-start (the clock time of its first row)")

    times: list[float] = []
    watts: list[float] = []
    skipped = 0
    for row in body:
        try:
            t = parse_time(row[t_index], time_format)
            w = float(row[w_index]) * watts_scale
        except (ValueError, IndexError):
            skipped += 1
            continue
        times.append(t)
        watts.append(w)
    if len(times) < 2:
        raise MeterError(
            f"{path}: fewer than 2 usable rows (skipped {skipped}). "
            "Check --time-col, --watts-col and --time-format."
        )
    if time_format == "elapsed":
        first = times[0]
        times = [start_unix + (t - first) for t in times]
    return MeterLog(times, watts, source=path.name, simulated=simulated)


# ---------------------------------------------------------------------------
# Reading a saved benchmark back in
# ---------------------------------------------------------------------------

@dataclass
class SavedBenchmark:
    folder: Path
    result: dict

    @property
    def name(self) -> str:
        return self.result["workload"]["name"]

    @property
    def timing_only(self) -> bool:
        return bool(self.result.get("timing_only"))

    def measured_runs(self) -> list[dict]:
        return [r for r in self.result["runs"] if not r["warmup"]]

    def idle_span(self) -> tuple[float, float]:
        start = self.result["idle_started_at_unix"]
        return start, start + self.result["idle_seconds"]

    def window_span(self, run: dict) -> tuple[float, float]:
        return run["started_at_unix"] + run["window_start_s"], run["started_at_unix"] + run["window_end_s"]

    def time_span(self) -> tuple[float, float]:
        starts = [self.idle_span()[0]] + [self.window_span(r)[0] for r in self.result["runs"]]
        ends = [self.idle_span()[1]] + [self.window_span(r)[1] for r in self.result["runs"]]
        return min(starts), max(ends)

    def reference_series(self) -> tuple[list[float], list[float]]:
        """What we expect the meter's shape to follow, as (unix time, value) points.

        With a GPU sensor this is the sensor's own power trace. Without one it
        is a simple 0/1 signal: 1 inside each measured section, 0 outside.
        """
        times: list[float] = []
        values: list[float] = []
        files = [(self.result.get("idle_trace_file"), None)]
        files += [(r.get("trace_file"), r) for r in self.result["runs"]]
        for file_name, run in files:
            if not file_name or not (self.folder / file_name).exists():
                continue
            trace = PowerTrace.from_csv(self.folder / file_name)
            for sample in trace.samples:
                times.append(trace.started_at_unix + sample.t)
                if not self.timing_only:
                    values.append(sample.watts)
                elif run is None:
                    values.append(0.0)
                else:
                    values.append(1.0 if run["window_start_s"] <= sample.t <= run["window_end_s"] else 0.0)
        return times, values


def load_benchmarks(target: str | Path) -> list[SavedBenchmark]:
    """Open one benchmark folder, or every benchmark inside a suite folder."""
    target = Path(target)
    if (target / "result.json").exists():
        return [SavedBenchmark(target, json.loads((target / "result.json").read_text()))]
    if (target / "suite.json").exists():
        index = json.loads((target / "suite.json").read_text())
        found = []
        for entry in index["workloads"]:
            folder = target / entry.get("folder", "")
            if entry["status"] == "ok" and (folder / "result.json").exists():
                found.append(SavedBenchmark(folder, json.loads((folder / "result.json").read_text())))
        if found:
            return found
    raise MeterError(f"{target} holds no result.json or suite.json; point at a folder that `wattlab run` or `suite` made")


# ---------------------------------------------------------------------------
# Lining the two clocks up
# ---------------------------------------------------------------------------

AMBIGUITY_GAP_S = 3.0     # shifts at least this far from the best one count as "a different answer"
AMBIGUITY_MARGIN = 0.02   # ... and are worrying if they score within this much of it

def estimate_clock_offset(
    meter: MeterLog,
    ref_times: list[float],
    ref_values: list[float],
    search_s: float = 30.0,
    step_s: float = 0.25,
    max_points: int = 800,
) -> tuple[float, float, bool]:
    """Find the shift that makes the meter's shape best match the reference.

    We try every shift from -search_s to +search_s. For each one we read the
    meter at the reference's time points and score how well the two series
    rise and fall together (correlation). The best-scoring shift wins.

    A shift is only allowed if the meter log still covers the whole reference
    after it. Without that rule a wrong shift can score well simply because a
    benchmark repeats: run, pause, run, pause looks the same one cycle later.

    Returns (offset, correlation, ambiguous), where pc_time = meter_time + offset.
    `ambiguous` is True when a clearly different shift scored almost as well,
    which means the pattern repeats and the answer should be checked by hand.
    """
    if len(ref_times) < 3 or not meter.times:
        return 0.0, 0.0, False
    stride = max(1, len(ref_times) // max_points)
    times = ref_times[::stride]
    values = ref_values[::stride]
    ref_start, ref_end = min(ref_times), max(ref_times)

    scores: list[tuple[float, float]] = []
    steps = int(round(search_s / step_s))
    for k in range(-steps, steps + 1):
        offset = k * step_s
        if not meter.covers(ref_start - offset, ref_end - offset):
            continue
        readings = [meter.watts_at(t - offset) for t in times]
        scores.append((offset, correlation(values, readings)))
    if not scores:
        return 0.0, 0.0, False

    # Best score wins; on an exact tie prefer the smaller shift.
    best_offset, best_score = max(scores, key=lambda pair: (pair[1], -abs(pair[0])))
    rivals = [score for offset, score in scores if abs(offset - best_offset) >= AMBIGUITY_GAP_S]
    ambiguous = bool(rivals) and best_score - max(rivals) < AMBIGUITY_MARGIN
    return best_offset, best_score, ambiguous


# ---------------------------------------------------------------------------
# The comparison
# ---------------------------------------------------------------------------

def compare(
    target: str | Path,
    meter: MeterLog | None = None,
    clock_offset: float | None = None,
    search_s: float = 30.0,
    adapter_efficiency: float | None = None,
    manual_idle_watts: float | None = None,
    manual_busy_watts: float | None = None,
    guard_s: float | None = None,
    save: bool = True,
) -> dict:
    """Compare saved benchmark(s) with a wall meter. Writes comparison.json next to the results.

    Give either a meter log, or two hand-read numbers (manual_idle_watts and
    manual_busy_watts) for a meter that cannot log.
    clock_offset=None means "work it out"; a number means "use exactly this".
    guard_s is how much to leave out at each end of every section; None picks
    two meter intervals (at least 1 second).
    """
    manual = meter is None
    if manual and (manual_idle_watts is None or manual_busy_watts is None):
        raise MeterError("give a meter log, or both --manual-idle and --manual-busy")
    if adapter_efficiency is not None and not 0.0 < adapter_efficiency <= 1.0:
        raise MeterError("adapter efficiency must be between 0 and 1, for example 0.88")

    target = Path(target)
    benchmarks = load_benchmarks(target)
    notes: list[str] = [
        "A wall meter sees the whole machine and the power adapter's losses, so it bounds the GPU sensor "
        "rather than proving it exact. Only the rise from idle to busy is compared."
    ]
    meter_info: dict = {"source": "hand-read values"} if manual else {
        "source": meter.source,
        "simulated": meter.simulated,
        "readings": len(meter.times),
        "median_interval_s": meter.median_interval_s(),
    }

    aligned = meter
    if not manual:
        if clock_offset is None:
            ref_times: list[float] = []
            ref_values: list[float] = []
            for bench in benchmarks:
                times, values = bench.reference_series()
                ref_times += times
                ref_values += values
            offset, score, ambiguous = estimate_clock_offset(meter, ref_times, ref_values, search_s=search_s)
            meter_info.update(clock_offset_s=offset, offset_method="auto", offset_correlation=score)
            if ambiguous:
                notes.append(
                    "Another clock offset, several seconds away, matched almost as well as the one chosen. "
                    "This happens when a benchmark is a regular cycle of short runs. Use longer runs or a longer "
                    "idle period, or set the offset by hand with --clock-offset."
                )
            if score < 0.5:
                notes.append(
                    f"The meter's shape matched the benchmark only weakly (correlation {score:.2f}). "
                    "The clock alignment may be wrong; check the meter log covers this benchmark, "
                    "or set the offset by hand with --clock-offset."
                )
            if abs(offset) >= search_s - 1e-9:
                notes.append("The best clock offset sits at the edge of the search range; widen it with --search-seconds.")
        else:
            offset = clock_offset
            meter_info.update(clock_offset_s=offset, offset_method="given")
        aligned = meter.shifted(offset)
        if guard_s is None:
            guard_s = max(2.0 * meter.median_interval_s(), 1.0)
        meter_info["guard_s"] = guard_s
    guard = 0.0 if manual else max(guard_s or 0.0, 0.0)

    outputs = []
    for bench in benchmarks:
        outputs.append(
            _compare_one(bench, aligned, manual_idle_watts, manual_busy_watts, adapter_efficiency, manual, guard)
        )

    overall: dict = {
        "meter": meter_info,
        "adapter_efficiency": adapter_efficiency,
        "notes": notes,
        "workloads": outputs,
    }

    # Across everything measured: when the sensor says the GPU drew 1 W more,
    # how much more did the wall see? A straight line through all runs answers that.
    xs = [r["sensor_delta_watts"] for o in outputs for r in o["runs"] if r.get("sensor_delta_watts") is not None]
    ys = [r["wall_delta_watts"] for o in outputs for r in o["runs"] if r.get("sensor_delta_watts") is not None]
    fit = linear_fit(xs, ys)
    if fit and len(set(round(x, 1) for x in xs)) >= 3:
        fit["sensor_min_watts"], fit["sensor_max_watts"] = min(xs), max(xs)
        overall["wall_vs_sensor_fit"] = fit

    if save:
        for bench, output in zip(benchmarks, outputs):
            single = {k: v for k, v in overall.items() if k != "workloads"}
            single.pop("wall_vs_sensor_fit", None)
            single.update(output)
            (bench.folder / "comparison.json").write_text(json.dumps(single, indent=2))
        if (target / "suite.json").exists():
            (target / "suite-comparison.json").write_text(json.dumps(overall, indent=2))
    return overall


def _compare_one(
    bench: SavedBenchmark,
    meter: MeterLog | None,
    manual_idle: float | None,
    manual_busy: float | None,
    adapter_efficiency: float | None,
    manual: bool,
    guard_s: float = 0.0,
) -> dict:
    result = bench.result
    kind = result["workload"]["metric_kind"]
    warnings: list[str] = []
    sensor_idle = None if bench.timing_only else result["idle_watts"]

    if manual:
        wall_idle, idle_readings = manual_idle, 0
    else:
        span_start, span_end = bench.time_span()
        if not meter.covers(span_start, span_end):
            raise MeterError(
                f"the meter log does not cover the whole '{bench.name}' benchmark "
                f"(benchmark {_clock(span_start)} to {_clock(span_end)}, "
                f"meter {_clock(meter.times[0])} to {_clock(meter.times[-1])} after alignment)"
            )
        idle_start, idle_end = _trim(*bench.idle_span(), guard_s)
        wall_idle, idle_readings = meter.mean_watts(idle_start, idle_end)
        if idle_readings < 3:
            warnings.append("fewer than 3 meter readings fell in the idle period; use a longer --idle-seconds")
        if sensor_idle is not None:
            # Use the sensor over the very same trimmed stretch, so both sides are treated alike.
            sensor_idle = _sensor_mean(
                bench, result.get("idle_trace_file"), result["idle_started_at_unix"], idle_start, idle_end, sensor_idle
            )

    runs = []
    for run in bench.measured_runs():
        full_start, full_end = bench.window_span(run)
        duration = full_end - full_start
        start, end = _trim(full_start, full_end, guard_s)
        sensor_mean = run["mean_watts"]
        if manual:
            wall_mean, readings = manual_busy, 0
        else:
            wall_mean, readings = meter.mean_watts(start, end)
            if not bench.timing_only:
                sensor_mean = _sensor_mean(bench, run.get("trace_file"), run["started_at_unix"], start, end, sensor_mean)
        wall_delta = wall_mean - wall_idle
        entry: dict = {
            "index": run["index"],
            "window_s": duration,
            "meter_readings": readings,
            "wall_mean_watts": wall_mean,
            "wall_delta_watts": wall_delta,
            "wall_energy_joules": wall_mean * duration,
            "metric_value": run["metric_value"],
            "system_efficiency": efficiency(kind, run["metric_value"], wall_mean, wall_mean * duration),
            "system_efficiency_net": efficiency(kind, run["metric_value"], wall_delta, wall_delta * duration),
        }
        if not bench.timing_only:
            sensor_delta = sensor_mean - sensor_idle
            entry["sensor_mean_watts"] = sensor_mean
            entry["sensor_delta_watts"] = sensor_delta
            # Of the extra power the wall saw, how much does the GPU sensor account for?
            entry["sensor_share_of_wall_delta"] = sensor_delta / wall_delta if wall_delta > 0 else None
            if adapter_efficiency:
                # Power that actually reached the machine's parts, after adapter losses.
                delivered = wall_delta * adapter_efficiency
                entry["delivered_delta_watts"] = delivered
                entry["non_gpu_delta_watts"] = delivered - sensor_delta
        runs.append(entry)

    if not manual and any(r["meter_readings"] < 5 for r in runs):
        warnings.append(
            "fewer than 5 meter readings fell inside some measured sections; "
            "the meter logs too slowly for runs this short, so lengthen the workload"
        )
    if any(r["wall_delta_watts"] <= 0 for r in runs):
        warnings.append("the wall meter did not read higher during the workload than at idle; check the alignment")
    shares = [r["sensor_share_of_wall_delta"] for r in runs if r.get("sensor_share_of_wall_delta") is not None]
    if shares and statistics.fmean(shares) > 1.0:
        warnings.append(
            "the GPU sensor reports a bigger rise than the wall meter saw, which cannot be physically right; "
            "suspect the clock alignment, a slow meter, or a sensor that over-reports"
        )

    def stats(key: str) -> dict:
        return summarize([r[key] for r in runs if r.get(key) is not None])

    return {
        "name": bench.name,
        "folder": bench.folder.name,
        "timing_only": bench.timing_only,
        "metric_name": result["workload"]["metric_name"],
        "metric_kind": kind,
        "idle": {"sensor_watts": sensor_idle, "wall_watts": wall_idle, "meter_readings": idle_readings},
        "runs": runs,
        "summary": {
            "wall_mean_watts": stats("wall_mean_watts"),
            "wall_delta_watts": stats("wall_delta_watts"),
            "sensor_delta_watts": stats("sensor_delta_watts"),
            "sensor_share_of_wall_delta": stats("sensor_share_of_wall_delta"),
            "system_efficiency": stats("system_efficiency"),
            "system_efficiency_net": stats("system_efficiency_net"),
        },
        "warnings": warnings,
    }


def _trim(start: float, end: float, guard_s: float) -> tuple[float, float]:
    """Cut a guard off both ends of a section, but never more than a fifth of it each side."""
    guard = min(guard_s, 0.2 * (end - start))
    return start + guard, end - guard


def _sensor_mean(
    bench: SavedBenchmark, trace_file: str | None, started_at_unix: float, start: float, end: float, fallback: float
) -> float:
    """The GPU sensor's average over an exact stretch of clock time, from its saved trace."""
    if not trace_file or not (bench.folder / trace_file).exists():
        return fallback
    trace = PowerTrace.from_csv(bench.folder / trace_file)
    part = trace.window(start - started_at_unix, end - started_at_unix)
    return part.mean_watts() if part.samples else fallback


def _clock(unix_time: float) -> str:
    return datetime.fromtimestamp(unix_time).strftime("%H:%M:%S")


# ---------------------------------------------------------------------------
# A made-up meter, for trying the pipeline before a real one arrives
# ---------------------------------------------------------------------------

def synthesize_meter_log(
    target: str | Path,
    base_watts: float = 30.0,
    cpu_extra_watts: float = 12.0,
    adapter_efficiency: float = 0.88,
    interval_s: float = 1.0,
    clock_offset_s: float = 3.0,
    noise_watts: float = 0.0,
    gpu_idle_watts: float = 15.0,
    gpu_busy_watts: float = 120.0,
    seed: int = 0,
) -> MeterLog:
    """Invent the log a wall meter would have produced for a saved benchmark.

    The model:  wall = base + (GPU power + extra CPU power while busy) / adapter efficiency

    The meter's clock is set clock_offset_s behind the PC's, so that the
    alignment step has something to find. This is a simulation for testing
    the pipeline. It is not a measurement.
    """
    benchmarks = load_benchmarks(target)
    rng = random.Random(seed)
    spans = [b.time_span() for b in benchmarks]
    start = min(s for s, _ in spans) - 8.0
    end = max(e for _, e in spans) + 8.0

    windows = [b.window_span(r) for b in benchmarks for r in b.result["runs"]]
    traces: list[tuple[float, PowerTrace]] = []
    for bench in benchmarks:
        if bench.timing_only:
            continue
        names = [bench.result.get("idle_trace_file")] + [r.get("trace_file") for r in bench.result["runs"]]
        for name in names:
            if name and (bench.folder / name).exists():
                trace = PowerTrace.from_csv(bench.folder / name)
                traces.append((trace.started_at_unix, trace))

    def busy(t: float) -> bool:
        return any(a <= t <= b for a, b in windows)

    recorded_floor = min((s.watts for _, tr in traces for s in tr.samples), default=None)

    def gpu_watts(t: float) -> float:
        for started, trace in traces:
            if trace.samples and started + trace.samples[0].t <= t <= started + trace.samples[-1].t:
                return trace.watts_at(t - started)
        if recorded_floor is not None:  # between recorded runs the card is idle
            return recorded_floor
        return gpu_busy_watts if busy(t) else gpu_idle_watts

    times: list[float] = []
    watts: list[float] = []
    t = start
    while t <= end:
        wall = base_watts + (gpu_watts(t) + (cpu_extra_watts if busy(t) else 0.0)) / adapter_efficiency
        if noise_watts:
            wall += rng.gauss(0.0, noise_watts)
        times.append(t - clock_offset_s)  # stamped by the meter's own (wrong) clock
        watts.append(wall)
        t += interval_s
    return MeterLog(times, watts, source="simulated meter", simulated=True)
