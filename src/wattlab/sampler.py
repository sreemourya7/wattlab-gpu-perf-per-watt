"""The sampler: turn a stream of watt readings into energy in joules.

Big picture
    A sensor only tells us power at one instant. A benchmark needs the total
    energy used over the whole run. So we read the sensor many times a second
    (sampling), keep every reading with its timestamp (a trace), and add up
    the area under that power-versus-time curve (integration).

        energy [joules] = power [watts] x time [seconds]
"""

from __future__ import annotations

import csv
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from wattlab.sensors import PowerSensor


@dataclass(frozen=True)
class Sample:
    """One reading: how many watts, and when (seconds since sampling began)."""

    t: float
    watts: float


@dataclass
class PowerTrace:
    """All the readings from one sampling session, plus the maths on top of them."""

    samples: list[Sample] = field(default_factory=list)
    sensor_name: str = ""
    # Wall-clock time (Unix seconds) of t = 0. Part 4 uses it to line this
    # trace up with an external meter that has its own clock.
    started_at_unix: float = 0.0

    @property
    def duration_s(self) -> float:
        if len(self.samples) < 2:
            return 0.0
        return self.samples[-1].t - self.samples[0].t

    def energy_joules(self) -> float:
        """Area under the power curve, using the trapezoid rule.

        Between two neighbouring samples we assume power moved in a straight
        line, so the energy for that slice is: average of the two powers x gap.
        """
        total = 0.0
        for a, b in zip(self.samples, self.samples[1:]):
            total += 0.5 * (a.watts + b.watts) * (b.t - a.t)
        return total

    def mean_watts(self) -> float:
        """Time-weighted average power: total energy divided by total time."""
        if self.duration_s == 0.0:
            return self.samples[0].watts if self.samples else 0.0
        return self.energy_joules() / self.duration_s

    def peak_watts(self) -> float:
        return max((s.watts for s in self.samples), default=0.0)

    def achieved_hz(self) -> float:
        """How many samples per second we really got (not what we asked for)."""
        if self.duration_s == 0.0:
            return 0.0
        return (len(self.samples) - 1) / self.duration_s

    def watts_at(self, t: float) -> float:
        """Power at any moment, read off the straight line between the two nearest samples."""
        if not self.samples:
            return 0.0
        if t <= self.samples[0].t:
            return self.samples[0].watts
        if t >= self.samples[-1].t:
            return self.samples[-1].watts
        for a, b in zip(self.samples, self.samples[1:]):
            if a.t <= t <= b.t:
                if b.t == a.t:
                    return b.watts
                share = (t - a.t) / (b.t - a.t)
                return a.watts + share * (b.watts - a.watts)
        return self.samples[-1].watts

    def window(self, t_start: float, t_end: float) -> "PowerTrace":
        """A new trace covering exactly the time range t_start..t_end.

        The range rarely begins and ends exactly on a sample, so we add one
        estimated point at each edge. Without them the partial slices at both
        ends would be dropped and short runs would lose energy.
        """
        if not self.samples or t_end < t_start:
            return PowerTrace([], self.sensor_name, self.started_at_unix)
        t_start = max(t_start, self.samples[0].t)
        t_end = min(t_end, self.samples[-1].t)
        inner = [s for s in self.samples if t_start < s.t < t_end]
        kept = [Sample(t_start, self.watts_at(t_start)), *inner]
        if t_end > t_start:
            kept.append(Sample(t_end, self.watts_at(t_end)))
        return PowerTrace(kept, self.sensor_name, self.started_at_unix)

    def to_csv(self, path: str | Path) -> None:
        with open(path, "w", newline="") as f:
            f.write(f"# sensor={self.sensor_name}\n")
            f.write(f"# started_at_unix={self.started_at_unix!r}\n")
            writer = csv.writer(f)
            writer.writerow(["t_seconds", "watts"])
            for s in self.samples:
                writer.writerow([f"{s.t:.6f}", f"{s.watts:.3f}"])

    @classmethod
    def from_csv(cls, path: str | Path) -> "PowerTrace":
        trace = cls()
        with open(path, newline="") as f:
            data_lines = []
            for line in f:
                if line.startswith("# sensor="):
                    trace.sensor_name = line[len("# sensor="):].strip()
                elif line.startswith("# started_at_unix="):
                    trace.started_at_unix = float(line.split("=", 1)[1])
                elif not line.startswith("#"):
                    data_lines.append(line)
        for row in csv.DictReader(data_lines):
            trace.samples.append(Sample(float(row["t_seconds"]), float(row["watts"])))
        return trace


class PowerSampler:
    """Reads a sensor on a background thread while your workload runs.

    Use it as a context manager:

        with PowerSampler(sensor, hz=10) as sampler:
            run_my_benchmark()
        trace = sampler.trace
        print(trace.energy_joules())
    """

    def __init__(self, sensor: PowerSensor, hz: float = 10.0) -> None:
        if hz <= 0:
            raise ValueError("hz must be positive")
        self.sensor = sensor
        self.period_s = 1.0 / hz
        self.trace = PowerTrace(sensor_name=sensor.name)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._error: BaseException | None = None
        self._t0 = 0.0

    def elapsed(self) -> float:
        """Seconds since sampling began, on the same clock the samples use.

        Call this to mark moments in your workload ("the benchmark started here").
        """
        return time.perf_counter() - self._t0

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("this sampler was already started")
        self.trace.started_at_unix = time.time()
        self._t0 = time.perf_counter()
        self._thread = threading.Thread(target=self._loop, name="wattlab-sampler", daemon=True)
        self._thread.start()

    def stop(self) -> PowerTrace:
        if self._thread is None:
            raise RuntimeError("this sampler was never started")
        self._stop.set()
        self._thread.join()
        if self._error is not None:
            raise self._error
        return self.trace

    def _loop(self) -> None:
        tick = 0
        try:
            while True:
                self._take_sample()
                tick += 1
                # Aim for fixed points in time (t0 + 1 period, t0 + 2 periods, ...)
                # instead of "sleep one period after each read". That way the time
                # a read takes does not pile up and slowly stretch the schedule.
                next_time = self._t0 + tick * self.period_s
                wait = next_time - time.perf_counter()
                if wait < 0:
                    # We fell behind (slow read). Skip the missed slots, don't burst.
                    tick = int((time.perf_counter() - self._t0) / self.period_s) + 1
                    wait = self._t0 + tick * self.period_s - time.perf_counter()
                if self._stop.wait(max(wait, 0.0)):
                    break
            # One last reading at the moment we stop, so the trace covers the
            # full run and the final slice of energy is not lost.
            self._take_sample()
        except BaseException as exc:  # report sensor failures to the caller of stop()
            self._error = exc

    def _take_sample(self) -> None:
        watts = self.sensor.read_watts()
        self.trace.samples.append(Sample(time.perf_counter() - self._t0, watts))

    def __enter__(self) -> "PowerSampler":
        self.start()
        return self

    def __exit__(self, *exc_info) -> None:
        self.stop()


def estimate_refresh_period(sensor: PowerSensor, seconds: float = 3.0) -> float | None:
    """Estimate how often the sensor's value really changes.

    We read as fast as we can and note each moment the value changes. The
    typical gap between changes is the sensor's own refresh period. Sampling
    faster than that only returns the same number again.

    Returns None if the value never changed (for example a perfectly idle GPU).
    """
    change_times: list[float] = []
    t0 = time.perf_counter()
    last = sensor.read_watts()
    while (now := time.perf_counter() - t0) < seconds:
        value = sensor.read_watts()
        if value != last:
            change_times.append(now)
            last = value
        time.sleep(0.001)
    if len(change_times) < 3:
        return None
    gaps = sorted(b - a for a, b in zip(change_times, change_times[1:]))
    # The smallest gaps are the real refresh ticks; long gaps are just moments
    # where the value happened to stay the same across a refresh.
    lower_half = gaps[: max(1, len(gaps) // 2)]
    return lower_half[len(lower_half) // 2]
