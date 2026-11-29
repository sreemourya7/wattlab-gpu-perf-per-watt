"""Command line for wattlab.

    wattlab sample --seconds 10 --hz 10 --out trace.csv
    wattlab probe

Add --sim to either command to use the simulated sensor (no GPU needed).
"""

from __future__ import annotations

import argparse
import math
import sys
import time

from wattlab.sampler import PowerSampler, estimate_refresh_period
from wattlab.sensors import NvmlSensor, PowerSensor, SensorError, SimulatedSensor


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
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except SensorError as exc:
        print(f"Sensor problem: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
