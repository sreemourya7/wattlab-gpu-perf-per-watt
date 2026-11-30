"""Power sensors: the places a watt reading can come from.

Every sensor answers one question: "how many watts right now?"
The rest of wattlab only talks to that one method, so it does not care
whether the number comes from a real GPU or from a simulation.

    NvmlSensor       the GPU's own on-board sensor, read through NVIDIA's NVML library
    SimulatedSensor  a fake sensor with a known answer, used for tests and for
                     trying the tool on a machine with no NVIDIA GPU
"""

from __future__ import annotations

import time
import zlib
from typing import Callable, Protocol


class SensorError(RuntimeError):
    """The sensor could not be opened, or it cannot report power on this machine."""


class PowerSensor(Protocol):
    """Anything with these members can be used as a sensor."""

    name: str

    def read_watts(self) -> float:
        """Return the current power draw in watts."""
        ...

    def close(self) -> None:
        """Release the sensor."""
        ...


class NvmlSensor:
    """Reads GPU power from the sensor built into the graphics card.

    NVML (NVIDIA Management Library) is the same source `nvidia-smi` uses.
    It reports power in milliwatts, so we divide by 1000.
    """

    def __init__(self, gpu_index: int = 0) -> None:
        try:
            import pynvml
        except ImportError as exc:
            raise SensorError(
                "The NVML Python bindings are missing. Install them with: pip install nvidia-ml-py"
            ) from exc

        self._nvml = pynvml
        try:
            pynvml.nvmlInit()
        except pynvml.NVMLError as exc:
            raise SensorError(
                f"Could not start NVML ({exc}). Is an NVIDIA GPU and driver installed? "
                "Use --sim to try the tool without one."
            ) from exc

        try:
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
            raw_name = pynvml.nvmlDeviceGetName(self._handle)
        except pynvml.NVMLError as exc:
            pynvml.nvmlShutdown()
            raise SensorError(f"Could not open GPU {gpu_index} ({exc}).") from exc

        # Older versions of the bindings return bytes, newer ones return str.
        self.name = raw_name.decode() if isinstance(raw_name, bytes) else str(raw_name)

        # Some GPUs (often laptop ones) have no readable power sensor.
        # Find that out now, with a clear message, instead of mid-benchmark.
        try:
            self.read_watts()
        except pynvml.NVMLError as exc:
            pynvml.nvmlShutdown()
            raise SensorError(
                f"{self.name} does not report power through NVML ({exc}). "
                "On this machine power has to come from an external meter instead."
            ) from exc

    def read_watts(self) -> float:
        milliwatts = self._nvml.nvmlDeviceGetPowerUsage(self._handle)
        return milliwatts / 1000.0

    def describe(self) -> dict:
        """Facts about the card and driver, saved with every result.

        A benchmark number means little without knowing what it was measured on.
        Each field is optional: a GPU that does not report one simply leaves it out.
        """
        nvml = self._nvml
        info: dict = {"gpu": self.name, "power_source": "NVML on-board sensor"}

        def attempt(key: str, read) -> None:
            try:
                value = read()
            except nvml.NVMLError:
                return
            info[key] = value.decode() if isinstance(value, bytes) else value

        attempt("driver_version", nvml.nvmlSystemGetDriverVersion)
        attempt("memory_total_mb", lambda: nvml.nvmlDeviceGetMemoryInfo(self._handle).total // (1024 * 1024))
        attempt("power_limit_watts", lambda: nvml.nvmlDeviceGetPowerManagementLimit(self._handle) / 1000.0)
        return info

    def read_temp_c(self) -> float | None:
        """GPU temperature in Celsius, or None if this GPU does not report it."""
        try:
            return float(self._nvml.nvmlDeviceGetTemperature(self._handle, self._nvml.NVML_TEMPERATURE_GPU))
        except self._nvml.NVMLError:
            return None

    def close(self) -> None:
        try:
            self._nvml.nvmlShutdown()
        except self._nvml.NVMLError:
            pass


class SimulatedSensor:
    """A fake sensor whose power is a known function of time.

    Because we know the true answer, we can check that the sampler and the
    energy maths are correct before trusting them on real hardware.

    power_fn       seconds since the sensor was created -> watts
    update_period  if set, the reading only refreshes this often (in seconds),
                   which imitates a real sensor that updates on its own schedule
    """

    def __init__(
        self,
        power_fn: Callable[[float], float] | None = None,
        update_period: float | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.name = "simulated GPU"
        self._power_fn = power_fn or default_profile
        self._update_period = update_period
        self._clock = clock
        self._t0 = clock()

    def read_watts(self) -> float:
        t = self._clock() - self._t0
        if self._update_period:
            # Snap time down to the last refresh, so the value holds between refreshes.
            t = (t // self._update_period) * self._update_period
        return float(self._power_fn(t))

    def close(self) -> None:
        pass


class PhaseSimulatedSensor:
    """A fake GPU whose power follows what the workload is doing.

    The benchmark runner announces events ("process_start", "begin", "end",
    "process_end"); pass this sensor's on_phase method as the runner's hook
    and the simulated power steps between three levels, like a real card:

        idle     nothing running
        loading  the program is alive but not yet in its measured section
        busy     inside the measured section
    """

    def __init__(self, idle_watts: float = 15.0, loading_watts: float = 40.0, busy_watts: float = 120.0) -> None:
        self.name = "simulated GPU"
        self.levels = {"idle": idle_watts, "loading": loading_watts, "busy": busy_watts}
        self._phase = "idle"

    def new_workload(self, name: str) -> None:
        """Give each workload its own made-up busy power (70 to 129 W, fixed by its name).

        Real workloads draw different amounts of power; without this every
        simulated one would sit at the same level and the comparisons in the
        report would have nothing to show.
        """
        self.levels["busy"] = 70.0 + zlib.crc32(name.encode()) % 60

    def on_phase(self, event: str) -> None:
        self._phase = {
            "process_start": "loading",
            "begin": "busy",
            "end": "loading",
            "process_end": "idle",
        }.get(event, self._phase)

    def describe(self) -> dict:
        return {"gpu": self.name, "power_source": "simulation (not a measurement)", "simulated": True}

    def read_watts(self) -> float:
        return self.levels[self._phase]

    def close(self) -> None:
        pass


class NullSensor:
    """A stand-in for a GPU that has no readable power sensor.

    It records no power at all. The benchmark still runs and still saves the
    exact times of every measured section, and `wattlab compare` later fills in
    power from a wall meter's log for those same times.
    """

    timing_only = True

    def __init__(self) -> None:
        self.name = "no power sensor (timing only)"

    def describe(self) -> dict:
        return {"gpu": "not read", "power_source": "none (timing only)", "timing_only": True}

    def read_watts(self) -> float:
        return 0.0

    def close(self) -> None:
        pass


def default_profile(t: float) -> float:
    """A simple made-up workload: idle, then a burst of work, then idle again."""
    idle_watts, busy_watts = 15.0, 120.0
    return busy_watts if 2.0 <= t < 6.0 else idle_watts
