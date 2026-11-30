"""Command line for wattlab.

    wattlab sample --seconds 10 --hz 10 --out trace.csv
    wattlab probe
    wattlab run --name demo -- python examples/fake_workload.py

Add --sim to either command to use the simulated sensor (no GPU needed).
"""

from __future__ import annotations

import argparse
import math
import sys
import time

from datetime import datetime
from pathlib import Path

from wattlab.runner import BenchmarkResult, run_benchmark
from wattlab.sampler import PowerSampler, estimate_refresh_period
from wattlab.sensors import NvmlSensor, PhaseSimulatedSensor, PowerSensor, SensorError, SimulatedSensor
from wattlab.workload import Workload, WorkloadError


def open_sensor(args: argparse.Namespace) -> PowerSensor:
    if args.sim:
        return SimulatedSensor(update_period=0.1)
    return NvmlSensor(gpu_index=args.gpu)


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
    if not command:
        print("Give the workload command after --, for example:", file=sys.stderr)
        print("  wattlab run --name demo -- python examples/fake_workload.py", file=sys.stderr)
        return 2

    workload = Workload(
        name=args.name,
        command=command,
        metric_name=args.metric_name,
        metric_regex=args.metric_regex,
        metric_kind=args.metric_kind,
        timeout_s=args.timeout,
    )
    on_phase = None
    if args.sim:
        sensor: PowerSensor = PhaseSimulatedSensor()
        on_phase = sensor.on_phase
    else:
        sensor = NvmlSensor(gpu_index=args.gpu)

    out_dir = args.out
    if out_dir is None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        out_dir = Path("results") / args.name / stamp

    print(f"Workload: {workload.name}   command: {' '.join(command)}")
    print(f"Sensor:   {sensor.name}")
    try:
        result = run_benchmark(
            workload,
            sensor,
            hz=args.hz,
            repeats=args.repeats,
            warmup=args.warmup,
            idle_seconds=args.idle_seconds,
            cooldown_seconds=args.cooldown,
            out_dir=out_dir,
            on_phase=on_phase,
        )
    finally:
        sensor.close()

    print_summary(result, workload)
    print(f"\nSaved to {out_dir}")
    return 0


def print_summary(result: BenchmarkResult, workload: Workload) -> None:
    s = result.summary
    n = s["efficiency"]["n"]
    unit = f"{workload.metric_name} per watt" if workload.metric_kind == "rate" else f"{workload.metric_name} per joule"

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
    line("mean power", s["mean_watts"], "W")
    line("energy per run", s["energy_joules"], "J")
    line("efficiency", s["efficiency"], unit)
    line("efficiency above idle", s["efficiency_net"], unit)
    for warning in result.warnings:
        print(f"  note: {warning}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="wattlab", description="GPU performance-per-watt measurement.")
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--gpu", type=int, default=0, help="GPU index (default 0)")
    common.add_argument("--sim", action="store_true", help="use the simulated sensor instead of a real GPU")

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
        parents=[common],
        help="benchmark a workload: idle baseline, warm-up, repeated measured runs",
        usage="wattlab run [options] -- <workload command>",
    )
    p.add_argument("--name", default="workload", help="short name for this workload")
    p.add_argument("--metric-name", default="score", help="what the workload's number is called, e.g. gflops")
    p.add_argument(
        "--metric-regex",
        default=Workload.__dataclass_fields__["metric_regex"].default,
        help="pattern that finds the number in the workload's output (first group = the number)",
    )
    p.add_argument("--metric-kind", choices=["rate", "count"], default="rate",
                   help="rate = units per second, count = total units of work")
    p.add_argument("--repeats", type=int, default=5, help="measured runs (default 5)")
    p.add_argument("--warmup", type=int, default=1, help="runs thrown away first (default 1)")
    p.add_argument("--idle-seconds", type=float, default=5.0, help="idle baseline length (default 5)")
    p.add_argument("--cooldown", type=float, default=2.0, help="pause between runs in seconds (default 2)")
    p.add_argument("--hz", type=float, default=10.0, help="samples per second (default 10)")
    p.add_argument("--timeout", type=float, default=None, help="stop a run after this many seconds")
    p.add_argument("--out", default=None, help="folder for results (default results/<name>/<time>)")
    p.add_argument("workload_command", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
    p.set_defaults(func=cmd_run)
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


if __name__ == "__main__":
    raise SystemExit(main())
