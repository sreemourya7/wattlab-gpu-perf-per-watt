"""Command line for wattlab.

    wattlab doctor                                         check this machine first
    wattlab sample --seconds 10 --out trace.csv            record power for a fixed time
    wattlab probe                                          how often the sensor refreshes
    wattlab run --config workloads/matmul-cublas.toml      benchmark one workload
    wattlab run --name demo -- python my_benchmark.py      benchmark any command
    wattlab suite workloads/                               benchmark every config in a folder
    wattlab compare results/suite-X --meter-csv meter.csv  check against a wall power meter
    wattlab report results/suite-X                         write report.md with tables and charts

Add --sim to any command to use a simulated sensor (no GPU needed).
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from datetime import datetime
from pathlib import Path

from wattlab.config import ConfigError, RunSettings, find_configs, load_config
from wattlab.doctor import print_checks, run_checks
from wattlab.meter import MeterError, compare, load_meter_csv, synthesize_meter_log
from wattlab.report import build_report
from wattlab.runner import BenchmarkResult, run_benchmark
from wattlab.sampler import PowerSampler, estimate_refresh_period
from wattlab.sensors import (
    NullSensor,
    NvmlSensor,
    PhaseSimulatedSensor,
    PowerSensor,
    SensorError,
    SimulatedSensor,
)
from wattlab.suite import run_suite
from wattlab.workload import Workload, WorkloadError, efficiency_unit

DEFAULT_METRIC_REGEX = Workload.__dataclass_fields__["metric_regex"].default


def open_sensor(args: argparse.Namespace) -> PowerSensor:
    if args.sim:
        return SimulatedSensor(update_period=0.1)
    return NvmlSensor(gpu_index=args.gpu)


def open_benchmark_sensor(args: argparse.Namespace):
    """Sensor for run/suite. The simulated one also needs to hear what the workload is doing."""
    if args.no_sensor:
        return NullSensor(), None
    if args.sim:
        sensor = PhaseSimulatedSensor()
        return sensor, sensor.on_phase
    return NvmlSensor(gpu_index=args.gpu), None


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def run_overrides(args: argparse.Namespace) -> dict:
    """Run settings typed on the command line. Unset ones stay None and do not override."""
    return {
        "repeats": args.repeats,
        "warmup": args.warmup,
        "idle_seconds": args.idle_seconds,
        "cooldown_seconds": args.cooldown,
        "hz": args.hz,
    }


def cmd_sample(args: argparse.Namespace) -> int:
    sensor = open_sensor(args)
    print(f"Sensor: {sensor.name}")
    print(f"Sampling for {args.seconds:g} s at {args.hz:g} Hz ...")
    try:
        with PowerSampler(sensor, hz=args.hz) as sampler:
            time.sleep(args.seconds)
    finally:
        sensor.close()

    trace = sampler.trace
    print(f"  samples      {len(trace.samples)}")
    print(f"  duration     {trace.duration_s:.2f} s")
    print(f"  actual rate  {trace.achieved_hz():.1f} Hz")
    print(f"  mean power   {trace.mean_watts():.2f} W")
    print(f"  peak power   {trace.peak_watts():.2f} W")
    print(f"  energy       {trace.energy_joules():.1f} J")
    if args.out:
        trace.to_csv(args.out)
        print(f"Trace saved to {args.out}")
    return 0


def cmd_probe(args: argparse.Namespace) -> int:
    if args.sim:
        # A wobbling load that refreshes every 100 ms, so there is something to detect.
        sensor: PowerSensor = SimulatedSensor(
            power_fn=lambda t: 60.0 + 20.0 * math.sin(7.0 * t), update_period=0.1
        )
    else:
        sensor = open_sensor(args)
    print(f"Sensor: {sensor.name}")
    print(f"Reading as fast as possible for {args.seconds:g} s ...")
    try:
        period = estimate_refresh_period(sensor, seconds=args.seconds)
    finally:
        sensor.close()
    if period is None:
        print("The reading barely changed, so the refresh period could not be measured.")
        print("Run this again while the GPU is busy.")
        return 1
    print(f"  sensor refreshes about every {period * 1000:.0f} ms (about {1 / period:.0f} times a second)")
    print(f"  so sampling faster than {1 / period:.0f} Hz adds no new information")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    command = list(args.workload_command)
    if command and command[0] == "--":
        command = command[1:]

    meta: dict = {}
    if args.config:
        if command:
            print("Use either --config or a command after --, not both.", file=sys.stderr)
            return 2
        config = load_config(args.config)
        workload = config.workload
        settings = config.settings.merged(run_overrides(args))
        meta = {"description": config.description, "domain": config.domain, "config": Path(args.config).name}
    elif command:
        workload = Workload(
            name=args.name or "workload",
            command=command,
            metric_name=args.metric_name or "score",
            metric_regex=args.metric_regex or DEFAULT_METRIC_REGEX,
            metric_kind=args.metric_kind or "rate",
            timeout_s=args.timeout,
        )
        settings = RunSettings().merged(run_overrides(args))
    else:
        print("Give a config file or a command, for example:", file=sys.stderr)
        print("  wattlab run --config workloads/matmul-cublas.toml", file=sys.stderr)
        print("  wattlab run --name demo -- python examples/fake_workload.py", file=sys.stderr)
        return 2

    sensor, on_phase = open_benchmark_sensor(args)
    out_dir = Path(args.out) if args.out else Path("results") / workload.name / timestamp()
    print(f"Workload: {workload.name}   command: {' '.join(workload.command)}")
    print(f"Sensor:   {sensor.name}")
    try:
        result = run_benchmark(
            workload,
            sensor,
            hz=settings.hz,
            repeats=settings.repeats,
            warmup=settings.warmup,
            idle_seconds=settings.idle_seconds,
            cooldown_seconds=settings.cooldown_seconds,
            out_dir=out_dir,
            on_phase=on_phase,
            meta=meta,
        )
    finally:
        sensor.close()

    print_summary(result, workload)
    print(f"\nSaved to {out_dir}")
    return 0


def print_summary(result: BenchmarkResult, workload: Workload) -> None:
    s = result.summary
    n = len(result.measured_runs())
    unit = efficiency_unit(workload.metric_name, workload.metric_kind)

    def line(label: str, stats: dict, unit_text: str) -> None:
        if stats.get("n", 0) == 0:
            print(f"  {label:<22} not available")
            return
        print(
            f"  {label:<22} {stats['mean']:.4g} +/- {stats['stdev']:.2g} {unit_text}"
            f"   (CV {stats['cv_percent']:.1f}%)"
        )

    print(f"\nSummary over {n} measured run{'s' if n != 1 else ''}")
    line(workload.metric_name, s[workload.metric_name], "")
    if not result.timing_only:
        line("mean power", s["mean_watts"], "W")
        line("energy per run", s["energy_joules"], "J")
        line("efficiency", s["efficiency"], unit)
        line("efficiency above idle", s["efficiency_net"], unit)
    for warning in result.warnings:
        print(f"  note: {warning}")


def cmd_suite(args: argparse.Namespace) -> int:
    configs = find_configs(args.targets)
    if not configs:
        print("No config files found. Point at .toml files or a folder that holds them.", file=sys.stderr)
        return 2

    sensor, on_phase = open_benchmark_sensor(args)
    out_dir = Path(args.out) if args.out else Path("results") / f"suite-{timestamp()}"
    print(f"Suite of {len(configs)} workload(s)   sensor: {sensor.name}")
    try:
        index = run_suite(configs, sensor, out_dir, overrides=run_overrides(args), on_phase=on_phase)
    finally:
        sensor.close()

    print("\nSuite summary")
    print(f"  {'workload':<20} {'score':>12} {'power':>9}   {'efficiency':<34} spread")
    failed = 0
    for entry in index["workloads"]:
        if entry["status"] != "ok":
            failed += 1
            print(f"  {entry['name']:<20} FAILED: {entry['reason'].splitlines()[0]}")
            continue
        unit = efficiency_unit(entry["metric_name"], entry["metric_kind"])
        if entry.get("timing_only"):
            print(f"  {entry['name']:<20} {entry['metric_mean']:>12.4g}   (timing only; add power with `wattlab compare`)")
            continue
        print(
            f"  {entry['name']:<20} {entry['metric_mean']:>12.4g} {entry['mean_watts']:>7.1f} W "
            f"  {(format(entry['efficiency_mean'], '.4g') + ' ' + unit):<34} CV {entry['efficiency_cv_percent']:.1f}%"
        )
    if index["system"].get("simulated"):
        print("\n  Power numbers above come from the simulated sensor. They are not measurements.")
    print(f"\nSaved to {out_dir}")
    return 1 if failed == len(index["workloads"]) else 0


def cmd_compare(args: argparse.Namespace) -> int:
    meter = None
    if args.meter_csv:
        start_unix = datetime.fromisoformat(args.meter_start).timestamp() if args.meter_start else None
        meter = load_meter_csv(
            args.meter_csv,
            time_col=args.time_col,
            watts_col=args.watts_col,
            time_format=args.time_format,
            start_unix=start_unix,
            watts_scale=args.watts_scale,
        )
        print(f"Meter log: {meter.source}   {len(meter.times)} readings, one every {meter.median_interval_s():.2g} s")
    report = compare(
        args.results,
        meter=meter,
        clock_offset=args.clock_offset,
        search_s=args.search_seconds,
        adapter_efficiency=args.adapter_efficiency,
        manual_idle_watts=args.manual_idle,
        manual_busy_watts=args.manual_busy,
        guard_s=args.guard_seconds,
    )
    print_comparison(report)
    print(f"\nSaved comparison.json in {args.results}")
    return 0


def print_comparison(report: dict) -> None:
    info = report["meter"]
    if "clock_offset_s" in info:
        how = "worked out from the data" if info["offset_method"] == "auto" else "given"
        line = f"Clock offset: {info['clock_offset_s']:+.2f} s ({how}"
        if "offset_correlation" in info:
            line += f", match {info['offset_correlation']:.2f}"
        print(line + ")")

    for item in report["workloads"]:
        s = item["summary"]
        unit = efficiency_unit(item["metric_name"], item["metric_kind"])
        print(f"\n{item['name']}")
        idle = item["idle"]
        if idle["sensor_watts"] is not None:
            print(f"  idle                     sensor {idle['sensor_watts']:7.2f} W    wall {idle['wall_watts']:7.2f} W")
        else:
            print(f"  idle                     wall {idle['wall_watts']:7.2f} W")
        print(f"  wall power while busy    {s['wall_mean_watts']['mean']:7.2f} W")
        print(f"  rise at the wall         {s['wall_delta_watts']['mean']:7.2f} W")
        if s["sensor_delta_watts"].get("n"):
            print(f"  rise at the GPU sensor   {s['sensor_delta_watts']['mean']:7.2f} W")
        if s["sensor_share_of_wall_delta"].get("n"):
            share = s["sensor_share_of_wall_delta"]
            print(f"  GPU sensor accounts for  {100 * share['mean']:5.1f}% of the rise at the wall")
        if s["system_efficiency"].get("n"):
            print(f"  whole-system efficiency  {s['system_efficiency']['mean']:.4g} {unit} (at the wall)")
        if s["system_efficiency_net"].get("n"):
            print(f"  above idle               {s['system_efficiency_net']['mean']:.4g} {unit} (at the wall)")
        for warning in item["warnings"]:
            print(f"  note: {warning}")

    fit = report.get("wall_vs_sensor_fit")
    if fit:
        print(
            f"\nAcross all runs: each extra watt the GPU sensor reports shows up as "
            f"{fit['slope']:.2f} W at the wall (R-squared {fit['r_squared']:.3f}, {fit['n']} runs)"
        )
    for note in report["notes"]:
        print(f"\nNote: {note}")


def cmd_fake_meter(args: argparse.Namespace) -> int:
    log = synthesize_meter_log(
        args.results, interval_s=args.interval, clock_offset_s=args.clock_offset, noise_watts=args.noise
    )
    log.to_csv(args.out)
    print(f"Wrote {len(log.times)} invented readings to {args.out}")
    print("This is a simulation for trying the pipeline. It is not a measurement.")
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    print("wattlab doctor: checking this machine\n")
    checks, advice = run_checks(gpu_index=args.gpu)
    print_checks(checks, advice)
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    path = build_report(args.results, out_dir=args.out, title=args.title, charts=not args.no_charts)
    charts = sorted(p.name for p in (path.parent / "charts").glob("*.png")) if not args.no_charts else []
    print(f"Wrote {path}")
    if charts:
        print(f"Charts: {', '.join(charts)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="wattlab", description="GPU performance-per-watt measurement.")
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--gpu", type=int, default=0, help="GPU index (default 0)")
    common.add_argument("--sim", action="store_true", help="use the simulated sensor instead of a real GPU")

    # Shared by `run` and `suite`. No defaults here: an unset flag must not
    # override what a config file says.
    bench = argparse.ArgumentParser(add_help=False)
    bench.add_argument("--repeats", type=int, help="measured runs (default 5)")
    bench.add_argument("--warmup", type=int, help="runs thrown away first (default 1)")
    bench.add_argument("--idle-seconds", type=float, help="idle baseline length (default 5)")
    bench.add_argument("--cooldown", type=float, help="pause between runs in seconds (default 2)")
    bench.add_argument("--hz", type=float, help="samples per second (default 10)")
    bench.add_argument("--out", help="folder for results (default: a new folder under results/)")
    bench.add_argument("--no-sensor", action="store_true",
                       help="for a GPU that cannot report power: record timing only, add power later with `compare`")

    p = sub.add_parser("doctor", help="check this machine: can GPU power be read, which workloads can run")
    p.add_argument("--gpu", type=int, default=0, help="GPU index (default 0)")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("sample", parents=[common], help="record GPU power for a fixed time")
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--hz", type=float, default=10.0, help="samples per second (default 10)")
    p.add_argument("--out", help="save the trace to this CSV file")
    p.set_defaults(func=cmd_sample)

    p = sub.add_parser("probe", parents=[common], help="measure how often the sensor's value refreshes")
    p.add_argument("--seconds", type=float, default=3.0)
    p.set_defaults(func=cmd_probe)

    p = sub.add_parser(
        "run",
        parents=[common, bench],
        help="benchmark one workload: idle baseline, warm-up, repeated measured runs",
        usage="wattlab run [options] --config FILE   |   wattlab run [options] -- <command>",
    )
    p.add_argument("--config", help="workload config file (.toml)")
    p.add_argument("--name", help="short name for the workload (command form)")
    p.add_argument("--metric-name", help="what the workload's number is called, e.g. gflops")
    p.add_argument("--metric-regex", help="pattern that finds the number in the output (first group = the number)")
    p.add_argument("--metric-kind", choices=["rate", "count"],
                   help="rate = units per second, count = total units of work")
    p.add_argument("--timeout", type=float, default=None, help="stop a run after this many seconds")
    p.add_argument("workload_command", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser(
        "suite", parents=[common, bench], help="benchmark several workload configs into one results folder"
    )
    p.add_argument("targets", nargs="+", help="config files, or folders containing .toml configs")
    p.set_defaults(func=cmd_suite)

    p = sub.add_parser("compare", help="compare saved results with a wall power meter")
    p.add_argument("results", help="a folder made by `wattlab run` or `wattlab suite`")
    p.add_argument("--meter-csv", help="the meter's log file (time and watts columns)")
    p.add_argument("--time-col", help="time column: its name, or its number counting from 0")
    p.add_argument("--watts-col", help="watts column: its name, or its number counting from 0")
    p.add_argument("--time-format", default="auto",
                   help='auto, unix, iso, elapsed, or a pattern such as "%%m/%%d/%%Y %%H:%%M:%%S"')
    p.add_argument("--meter-start", help="for elapsed logs: clock time of the first row, e.g. 2026-12-01T14:03:20")
    p.add_argument("--watts-scale", type=float, default=1.0, help="multiply readings by this (0.001 for milliwatts)")
    p.add_argument("--clock-offset", type=float, default=None,
                   help="seconds to add to the meter's times to match the PC clock (default: worked out automatically)")
    p.add_argument("--search-seconds", type=float, default=30.0,
                   help="how far apart the two clocks may be when working the offset out (default 30)")
    p.add_argument("--adapter-efficiency", type=float, default=None,
                   help="power adapter efficiency, e.g. 0.88, to estimate power delivered to the machine")
    p.add_argument("--guard-seconds", type=float, default=None,
                   help="time left out at each end of every section (default: two meter intervals, at least 1 s)")
    p.add_argument("--manual-idle", type=float, help="hand-read wall watts at idle (for a meter that cannot log)")
    p.add_argument("--manual-busy", type=float, help="hand-read wall watts during the workload")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("report", help="write a readable report (tables, charts, findings) for saved results")
    p.add_argument("results", help="a folder made by `wattlab run` or `wattlab suite`")
    p.add_argument("--out", help="where to write report.md and charts/ (default: inside the results folder)")
    p.add_argument("--title", help="heading for the report")
    p.add_argument("--no-charts", action="store_true", help="tables and findings only")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("fake-meter", help="invent a wall-meter log for saved results (to try `compare` without a meter)")
    p.add_argument("results", help="a folder made by `wattlab run` or `wattlab suite`")
    p.add_argument("--out", required=True, help="where to write the CSV")
    p.add_argument("--interval", type=float, default=0.25, help="seconds between readings (default 0.25)")
    p.add_argument("--clock-offset", type=float, default=3.0, help="how far the fake meter's clock is behind (default 3)")
    p.add_argument("--noise", type=float, default=0.5, help="random wobble in watts (default 0.5)")
    p.set_defaults(func=cmd_fake_meter)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except SensorError as exc:
        print(f"Sensor problem: {exc}", file=sys.stderr)
        return 2
    except WorkloadError as exc:
        print(f"Workload problem: {exc}", file=sys.stderr)
        return 3
    except ConfigError as exc:
        print(f"Config problem: {exc}", file=sys.stderr)
        return 2
    except MeterError as exc:
        print(f"Meter problem: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
