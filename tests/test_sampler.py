"""Checks for Part 1. Run with: pytest"""

import math
import time

import pytest

from wattlab.sampler import PowerSampler, PowerTrace, Sample, estimate_refresh_period
from wattlab.sensors import SimulatedSensor


def trace_of(points):
    return PowerTrace([Sample(t, w) for t, w in points])


def test_constant_power_energy_is_watts_times_seconds():
    # 100 W held for 2 s must be exactly 200 J.
    trace = trace_of([(0.0, 100.0), (1.0, 100.0), (2.0, 100.0)])
    assert trace.energy_joules() == pytest.approx(200.0)
    assert trace.mean_watts() == pytest.approx(100.0)


def test_ramp_energy_matches_triangle_area():
    # Power rising in a straight line from 0 W to 100 W over 4 s is a triangle:
    # area = half x base x height = 0.5 x 4 x 100 = 200 J.
    trace = trace_of([(0.0, 0.0), (1.0, 25.0), (2.0, 50.0), (4.0, 100.0)])
    assert trace.energy_joules() == pytest.approx(200.0)


def test_mean_is_time_weighted_when_samples_are_uneven():
    # 10 W for 9 s, then 110 W for the last 1 s. A plain average of the
    # readings would be misleading; the time-weighted mean must be used.
    trace = trace_of([(0.0, 10.0), (9.0, 10.0), (9.0, 110.0), (10.0, 110.0)])
    assert trace.energy_joules() == pytest.approx(9 * 10 + 1 * 110)
    assert trace.mean_watts() == pytest.approx(20.0)


def test_empty_and_single_sample_traces_do_not_crash():
    assert PowerTrace().energy_joules() == 0.0
    assert PowerTrace().mean_watts() == 0.0
    one = trace_of([(0.0, 42.0)])
    assert one.energy_joules() == 0.0
    assert one.mean_watts() == 42.0


def test_window_keeps_only_the_requested_time_range():
    trace = trace_of([(0.0, 10.0), (1.0, 10.0), (2.0, 50.0), (3.0, 50.0), (4.0, 10.0)])
    busy = trace.window(2.0, 3.0)
    assert [s.t for s in busy.samples] == [2.0, 3.0]
    assert busy.energy_joules() == pytest.approx(50.0)


def test_csv_round_trip(tmp_path):
    trace = trace_of([(0.0, 10.5), (0.1, 20.25), (0.2, 30.0)])
    trace.sensor_name = "test GPU"
    trace.started_at_unix = 1700000000.5
    path = tmp_path / "trace.csv"
    trace.to_csv(path)
    loaded = PowerTrace.from_csv(path)
    assert loaded.sensor_name == "test GPU"
    assert loaded.started_at_unix == 1700000000.5
    assert [(s.t, s.watts) for s in loaded.samples] == [(0.0, 10.5), (0.1, 20.25), (0.2, 30.0)]


def test_sampler_measures_known_energy_from_simulated_sensor():
    # A steady 80 W for about 0.6 s should come out close to 48 J.
    sensor = SimulatedSensor(power_fn=lambda t: 80.0)
    with PowerSampler(sensor, hz=50) as sampler:
        time.sleep(0.6)
    trace = sampler.trace
    assert trace.mean_watts() == pytest.approx(80.0)
    assert trace.energy_joules() == pytest.approx(80.0 * trace.duration_s)
    assert 0.55 < trace.duration_s < 0.9
    assert trace.achieved_hz() > 12  # generous: Windows timers and shared test machines are coarse


def test_sampler_captures_a_step_in_power():
    # 20 W, then 120 W after 0.3 s. Energy must sit between the two extremes
    # and close to the true value.
    sensor = SimulatedSensor(power_fn=lambda t: 120.0 if t >= 0.3 else 20.0)
    with PowerSampler(sensor, hz=100) as sampler:
        time.sleep(0.6)
    trace = sampler.trace
    true_energy = 20.0 * 0.3 + 120.0 * (trace.duration_s - 0.3)
    assert trace.energy_joules() == pytest.approx(true_energy, rel=0.08)
    assert trace.peak_watts() == 120.0


def test_sampler_reports_sensor_failure():
    class BrokenSensor:
        name = "broken"

        def read_watts(self):
            raise OSError("sensor unplugged")

        def close(self):
            pass

    sampler = PowerSampler(BrokenSensor(), hz=50)
    sampler.start()
    with pytest.raises(OSError):
        sampler.stop()


def test_refresh_period_estimate_matches_simulated_refresh():
    # The simulated sensor only updates every 50 ms; the probe should find that.
    sensor = SimulatedSensor(power_fn=lambda t: 50.0 + 10.0 * math.sin(40.0 * t), update_period=0.05)
    period = estimate_refresh_period(sensor, seconds=1.5)
    assert period == pytest.approx(0.05, abs=0.03)


def test_refresh_period_is_none_when_value_never_changes():
    sensor = SimulatedSensor(power_fn=lambda t: 15.0)
    assert estimate_refresh_period(sensor, seconds=0.3) is None
