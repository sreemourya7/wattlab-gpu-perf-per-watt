"""The benchmark runner: run a workload while sampling power, then score it.

Big picture
    Part 1 can turn sensor readings into joules. This part wraps a real
    workload in that measurement and answers the project's main question:

        efficiency = work done / energy used        (units per joule)

    For a speed metric this is the familiar "performance per watt":
        (units per second) / (joules per second) = units per joule

A full benchmark is:  idle baseline -> warm-up runs -> measured runs -> summary.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from wattlab.sampler import PowerSampler, PowerTrace
from wattlab.sensors import PowerSensor
from wattlab.stats import summarize
from wattlab.workload import COUNT, RATE, Workload, WorkloadError

PhaseHook = Callable[[str], None]
MIN_SAMPLES_IN_WINDOW = 10


@dataclass
class RunRecord:
    index: int
    warmup: bool
    window_s: float            # length of the measured part of the run
    used_markers: bool         # True if the workload marked its own begin and end
    samples: int               # sensor readings inside the window
    mean_watts: float
    peak_watts: float
    energy_joules: float
    net_mean_watts: float      # mean power minus the idle baseline
    net_energy_joules: float   # energy the workload added on top of idling
    metric_value: float
    efficiency: float | None   # units per joule, using all the power drawn (None without a sensor)
    efficiency_net: float | None  # units per joule, using only power above idle
    temp_start_c: float | None = None
    temp_end_c: float | None = None
    trace_file: str | None = None
    # Where the measured section sits in time. Part 4 uses these to find the
    # same stretch of time in an external meter's log.
    started_at_unix: float = 0.0   # wall-clock time of the trace's t = 0
    window_start_s: float = 0.0    # seconds after that
    window_end_s: float = 0.0


@dataclass
class BenchmarkResult:
    workload: dict
    sensor_name: str
    started_at_utc: str
    platform: str
    sampling_hz: float
    idle_seconds: float
    idle_watts: float
    cooldown_seconds: float
    idle_started_at_unix: float = 0.0
    idle_trace_file: str | None = None
    timing_only: bool = False   # True when there was no power sensor (see NullSensor)
    system: dict = field(default_factory=dict)   # GPU, driver, where the power numbers came from
    meta: dict = field(default_factory=dict)     # description, domain, config file
    runs: list[RunRecord] = field(default_factory=list)
    summary: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def measured_runs(self) -> list[RunRecord]:
        return [r for r in self.runs if not r.warmup]

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))


def efficiency(metric_kind: str, metric_value: float, mean_watts: float, energy_joules: float) -> float | None:
    """Work per joule. Returns None when the power figure is zero or negative."""
    if metric_kind == RATE:
        return metric_value / mean_watts if mean_watts > 0 else None
    if metric_kind == COUNT:
        return metric_value / energy_joules if energy_joules > 0 else None
    raise ValueError(metric_kind)


def measure_idle(sensor: PowerSensor, seconds: float, hz: float) -> PowerTrace:
    """Record power while nothing is running. Its average is the baseline we subtract."""
    with PowerSampler(sensor, hz=hz) as sampler:
        time.sleep(max(seconds, 0.0))
    return sampler.trace


def run_once(
    workload: Workload,
    sensor: PowerSensor,
    hz: float = 10.0,
    on_phase: PhaseHook | None = None,
) -> tuple[PowerTrace, float, float, bool, str]:
    """Run the workload once while sampling.

    Returns (trace, window_start, window_end, used_markers, output).
    The window is the part of the trace that counts: between the workload's
    two marker lines if it printed them, otherwise the whole life of the process.
    """
    notify = on_phase or (lambda event: None)
    env = {**os.environ, "PYTHONUNBUFFERED": "1", **workload.env}
    lines: list[str] = []
    t_begin: float | None = None
    t_end: float | None = None
    timed_out = threading.Event()

    with PowerSampler(sensor, hz=hz) as sampler:
        try:
            proc = subprocess.Popen(
                workload.command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                bufsize=1,
                cwd=workload.cwd,
                env=env,
            )
        except OSError as exc:
            raise WorkloadError(f"could not start {workload.command[0]!r}: {exc}") from exc

        t_proc_start = sampler.elapsed()
        notify("process_start")

        def kill_on_timeout() -> None:
            timed_out.set()
            proc.kill()

        timer = None
        if workload.timeout_s:
            timer = threading.Timer(workload.timeout_s, kill_on_timeout)
            timer.start()
        try:
            # Reading line by line lets us timestamp each marker the moment it arrives.
            assert proc.stdout is not None
            for line in proc.stdout:
                lines.append(line)
                if t_begin is None and workload.begin_marker in line:
                    t_begin = sampler.elapsed()
                    notify("begin")
                elif t_begin is not None and t_end is None and workload.end_marker in line:
                    t_end = sampler.elapsed()
                    notify("end")
            exit_code = proc.wait()
        finally:
            if timer:
                timer.cancel()
            if proc.poll() is None:  # we are leaving early (for example Ctrl+C): do not leave it running
                proc.kill()
                proc.wait()
            t_proc_end = sampler.elapsed()
            notify("process_end")

    output = "".join(lines)
    if timed_out.is_set():
        raise WorkloadError(f"{workload.name} was stopped after the {workload.timeout_s:g} s time limit")
    if exit_code != 0:
        tail = "".join(lines[-15:])
        last_line = next((line.strip() for line in reversed(lines) if line.strip()), "no output")
        # The first line carries the reason on its own, because summaries show only that line.
        raise WorkloadError(f"{workload.name} exited with code {exit_code}: {last_line}\nLast output:\n{tail}")

    used_markers = t_begin is not None and t_end is not None
    if used_markers:
        return sampler.trace, t_begin, t_end, True, output
    return sampler.trace, t_proc_start, t_proc_end, False, output


def run_benchmark(
    workload: Workload,
    sensor: PowerSensor,
    hz: float = 10.0,
    repeats: int = 5,
    warmup: int = 1,
    idle_seconds: float = 5.0,
    cooldown_seconds: float = 2.0,
    out_dir: str | Path | None = None,
    on_phase: PhaseHook | None = None,
    log: Callable[[str], None] = print,
    meta: dict | None = None,
) -> BenchmarkResult:
    """Idle baseline, warm-up runs, measured runs, summary. Optionally saved to out_dir."""
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    describe = getattr(sensor, "describe", lambda: {"gpu": sensor.name})
    _check_program_exists(workload)  # fail now, not after the idle measurement

    result = BenchmarkResult(
        workload=asdict(workload),
        sensor_name=sensor.name,
        started_at_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        platform=f"{platform.platform()} / Python {platform.python_version()}",
        sampling_hz=hz,
        idle_seconds=idle_seconds,
        idle_watts=0.0,
        cooldown_seconds=cooldown_seconds,
        system=describe(),
        meta=dict(meta or {}),
    )
    out_path = Path(out_dir) if out_dir else None
    if out_path:
        out_path.mkdir(parents=True, exist_ok=True)

    timing_only = bool(getattr(sensor, "timing_only", False))
    result.timing_only = timing_only

    log(f"Measuring idle power for {idle_seconds:g} s ...")
    idle_trace = measure_idle(sensor, idle_seconds, hz)
    result.idle_watts = idle_trace.mean_watts() if idle_seconds > 0 else 0.0
    result.idle_started_at_unix = idle_trace.started_at_unix
    if out_path:
        idle_trace.to_csv(out_path / "idle.trace.csv")
        result.idle_trace_file = "idle.trace.csv"
    if timing_only:
        log("  no power sensor: recording timing only")
    else:
        log(f"  idle baseline {result.idle_watts:.2f} W")

    read_temp = getattr(sensor, "read_temp_c", lambda: None)
    total = warmup + repeats
    for i in range(total):
        is_warmup = i < warmup
        label = f"warm-up {i + 1}/{warmup}" if is_warmup else f"run {i - warmup + 1}/{repeats}"
        if i > 0 and cooldown_seconds > 0:
            time.sleep(cooldown_seconds)

        temp_start = read_temp()
        trace, w_start, w_end, used_markers, output = run_once(workload, sensor, hz, on_phase)
        temp_end = read_temp()

        metric = workload.parse_metric(output)
        if metric is None:
            raise WorkloadError(
                f"{workload.name} finished but its metric was not found. "
                f"Pattern: {workload.metric_regex!r}. Last output:\n{output[-600:]}"
            )

        window = trace.window(w_start, w_end)
        window_s = window.duration_s
        mean_w = window.mean_watts()
        energy = window.energy_joules()
        net_mean = mean_w - result.idle_watts
        net_energy = energy - result.idle_watts * window_s
        gross = efficiency(workload.metric_kind, metric, mean_w, energy)
        if gross is None and not timing_only:
            raise WorkloadError(f"{workload.name}: measured power was zero, so efficiency is undefined")

        record = RunRecord(
            index=i + 1,
            warmup=is_warmup,
            window_s=window_s,
            used_markers=used_markers,
            samples=len(window.samples),
            mean_watts=mean_w,
            peak_watts=window.peak_watts(),
            energy_joules=energy,
            net_mean_watts=net_mean,
            net_energy_joules=net_energy,
            metric_value=metric,
            efficiency=gross,
            efficiency_net=efficiency(workload.metric_kind, metric, net_mean, net_energy),
            temp_start_c=temp_start,
            temp_end_c=temp_end,
            started_at_unix=trace.started_at_unix,
            window_start_s=window.samples[0].t if window.samples else w_start,
            window_end_s=window.samples[-1].t if window.samples else w_end,
        )
        if out_path:
            name = f"{'warmup' if is_warmup else 'run'}-{i + 1:02d}.trace.csv"
            trace.to_csv(out_path / name)
            record.trace_file = name
        result.runs.append(record)
        if timing_only:
            log(f"  {label:<13} {window_s:6.2f} s  {workload.metric_name}={metric:.4g}")
        else:
            log(
                f"  {label:<13} {window_s:6.2f} s  {mean_w:7.2f} W  {energy:8.1f} J  "
                f"{workload.metric_name}={metric:.4g}  {gross:.4g} per J"
            )

    measured = result.measured_runs()
    result.summary = {
        workload.metric_name: summarize([r.metric_value for r in measured]),
        "mean_watts": summarize([r.mean_watts for r in measured]),
        "energy_joules": summarize([r.energy_joules for r in measured]),
        "efficiency": summarize([r.efficiency for r in measured if r.efficiency is not None]),
        "efficiency_net": summarize([r.efficiency_net for r in measured if r.efficiency_net is not None]),
    }
    result.warnings = _collect_warnings(result, measured)
    if out_path:
        result.to_json(out_path / "result.json")
    return result


def _check_program_exists(workload: Workload) -> None:
    program = workload.command[0]
    if shutil.which(program):
        return
    if (Path(workload.cwd or ".") / program).exists():
        return
    raise WorkloadError(
        f"could not start {program!r}: the program was not found. "
        "Check that it is installed, or put its full path in the command."
    )


def _collect_warnings(result: BenchmarkResult, measured: list[RunRecord]) -> list[str]:
    """Things that make a result less trustworthy. Better said out loud than hidden."""
    warnings: list[str] = []
    if result.timing_only:
        warnings.append(
            "no power sensor was used, so this result has timing and scores only; "
            "run `wattlab compare` with a wall-meter log to add power and efficiency"
        )
        if not all(r.used_markers for r in measured):
            warnings.append(
                "the workload printed no begin/end markers, so start-up and shutdown are inside the measurement"
            )
        return warnings
    if any(r.samples < MIN_SAMPLES_IN_WINDOW for r in measured):
        warnings.append(
            f"some runs had fewer than {MIN_SAMPLES_IN_WINDOW} power samples in the measured window; "
            "make the workload run longer or raise the sampling rate"
        )
    if not all(r.used_markers for r in measured):
        warnings.append(
            "the workload printed no begin/end markers, so start-up and shutdown are inside the measurement"
        )
    cv = result.summary["efficiency"].get("cv_percent", 0.0)
    if len(measured) >= 2 and cv > 5.0:
        warnings.append(f"efficiency varied by {cv:.1f}% between runs (CV); results above 5% deserve a second look")
    if len(measured) < 3:
        warnings.append("fewer than 3 measured runs; the spread between runs is not well known")
    if any(r.net_mean_watts <= 0 for r in measured):
        warnings.append("power during the workload was not above idle; net efficiency is not meaningful")
    return warnings
