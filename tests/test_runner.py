"""Checks for Part 2. Run with: pytest"""

import json
import sys
from pathlib import Path

import pytest

from wattlab.runner import efficiency, run_benchmark, run_once
from wattlab.sampler import PowerTrace, Sample
from wattlab.sensors import PhaseSimulatedSensor
from wattlab.stats import summarize
from wattlab.workload import Workload, WorkloadError

FAKE = str(Path(__file__).resolve().parent.parent / "examples" / "fake_workload.py")


def fake_workload(*extra, **fields):
    return Workload(name="fake", command=[sys.executable, FAKE, *extra], metric_name="mops", **fields)


def quiet(_message):
    pass


# ---- pure maths -----------------------------------------------------------

def test_efficiency_for_a_rate_metric_is_rate_per_watt():
    # 300 units/s at 100 W = 3 units per joule.
    assert efficiency("rate", 300.0, mean_watts=100.0, energy_joules=999.0) == pytest.approx(3.0)


def test_efficiency_for_a_count_metric_is_count_per_joule():
    # 1000 units of work for 250 J = 4 units per joule.
    assert efficiency("count", 1000.0, mean_watts=999.0, energy_joules=250.0) == pytest.approx(4.0)


def test_rate_and_count_agree_on_the_same_run():
    # 50 units/s for 10 s at 20 W: 500 units, 200 J. Both routes must give 2.5 per joule.
    assert efficiency("rate", 50.0, 20.0, 200.0) == pytest.approx(efficiency("count", 500.0, 20.0, 200.0))


def test_efficiency_is_none_when_power_is_not_positive():
    assert efficiency("rate", 10.0, mean_watts=0.0, energy_joules=0.0) is None
    assert efficiency("count", 10.0, mean_watts=-1.0, energy_joules=-5.0) is None


def test_summarize_known_values():
    stats = summarize([10.0, 12.0, 14.0])
    assert stats["n"] == 3
    assert stats["mean"] == pytest.approx(12.0)
    assert stats["stdev"] == pytest.approx(2.0)
    assert stats["cv_percent"] == pytest.approx(100 * 2.0 / 12.0)
    assert summarize([7.0])["stdev"] == 0.0
    assert summarize([]) == {"n": 0}


def test_window_adds_estimated_points_at_both_edges():
    # Power climbs 0 -> 100 W over 10 s. Between t=2.5 and t=7.5 it goes 25 -> 75 W,
    # so the energy is the average (50 W) x 5 s = 250 J, even though no sample
    # sits exactly on either edge.
    trace = PowerTrace([Sample(float(t), 10.0 * t) for t in range(11)])
    window = trace.window(2.5, 7.5)
    assert window.samples[0] == Sample(2.5, 25.0)
    assert window.samples[-1] == Sample(7.5, 75.0)
    assert window.duration_s == pytest.approx(5.0)
    assert window.energy_joules() == pytest.approx(250.0)


def test_window_is_clamped_to_the_trace():
    trace = PowerTrace([Sample(0.0, 10.0), Sample(1.0, 10.0)])
    assert trace.window(-5.0, 99.0).energy_joules() == pytest.approx(10.0)
    assert trace.window(3.0, 2.0).samples == []


def test_metric_parsing_takes_the_last_match():
    w = fake_workload()
    assert w.parse_metric("score: 1.5\nnoise\nscore = 2.75\n") == 2.75
    assert w.parse_metric("nothing here") is None
    custom = Workload(name="x", command=["x"], metric_regex=r"GFLOPS\s+([\d.]+)")
    assert custom.parse_metric("N=4096 GFLOPS 812.4") == 812.4


def test_bad_workload_definitions_are_rejected_early():
    with pytest.raises(ValueError):
        Workload(name="x", command=["x"], metric_kind="speed")
    with pytest.raises(ValueError):
        Workload(name="x", command=[])


# ---- real subprocess, simulated sensor ------------------------------------

def test_markers_limit_the_measurement_to_the_working_part():
    sensor = PhaseSimulatedSensor(idle_watts=15, loading_watts=40, busy_watts=120)
    trace, start, end, used_markers, output = run_once(
        fake_workload("--load-seconds", "0.4", "--work-seconds", "0.8"), sensor, hz=100, on_phase=sensor.on_phase
    )
    assert used_markers
    assert 0.3 < start < 6.0            # the loading phase came first
    assert end - start == pytest.approx(0.8, abs=0.15)
    window = trace.window(start, end)
    # Inside the markers the simulated card is at its busy level, not the loading level.
    assert window.mean_watts() == pytest.approx(120.0, rel=0.08)
    assert "score:" in output


def test_without_markers_the_whole_process_is_measured():
    sensor = PhaseSimulatedSensor()
    trace, start, end, used_markers, _ = run_once(
        fake_workload("--load-seconds", "0.3", "--work-seconds", "0.3", "--no-markers"),
        sensor, hz=100, on_phase=sensor.on_phase,
    )
    assert not used_markers
    assert end - start > 0.55           # load + work, plus interpreter start-up


def test_full_benchmark_numbers_and_saved_files(tmp_path):
    sensor = PhaseSimulatedSensor(idle_watts=15, loading_watts=40, busy_watts=120)
    result = run_benchmark(
        fake_workload("--load-seconds", "0.2", "--work-seconds", "0.6"),
        sensor, hz=100, repeats=3, warmup=1, idle_seconds=0.3, cooldown_seconds=0.0,
        out_dir=tmp_path, on_phase=sensor.on_phase, log=quiet,
    )
    assert result.idle_watts == pytest.approx(15.0)
    assert len(result.runs) == 4
    assert [r.warmup for r in result.runs] == [True, False, False, False]
    assert result.summary["efficiency"]["n"] == 3     # the warm-up run is not counted

    for run in result.measured_runs():
        assert run.mean_watts == pytest.approx(120.0, rel=0.08)
        assert run.energy_joules == pytest.approx(run.mean_watts * run.window_s)
        assert run.net_mean_watts == pytest.approx(run.mean_watts - 15.0)
        assert run.efficiency == pytest.approx(run.metric_value / run.mean_watts)
        assert run.efficiency_net == pytest.approx(run.metric_value / run.net_mean_watts)
        assert run.efficiency_net > run.efficiency   # less power counted -> higher efficiency

    saved = json.loads((tmp_path / "result.json").read_text())
    assert saved["workload"]["name"] == "fake"
    assert len(saved["runs"]) == 4
    assert len(list(tmp_path.glob("*.trace.csv"))) == 5   # 4 runs + the idle period
    assert saved["idle_trace_file"] == "idle.trace.csv"
    first = saved["runs"][1]
    assert first["started_at_unix"] > 1_600_000_000       # a real wall-clock time
    assert first["window_end_s"] - first["window_start_s"] == pytest.approx(first["window_s"])
    reloaded = PowerTrace.from_csv(tmp_path / saved["runs"][1]["trace_file"])
    assert len(reloaded.samples) > 20


def test_short_unmarked_runs_are_flagged():
    sensor = PhaseSimulatedSensor()
    result = run_benchmark(
        fake_workload("--load-seconds", "0.1", "--work-seconds", "0.2", "--no-markers"),
        sensor, hz=100, repeats=2, warmup=0, idle_seconds=0.1, cooldown_seconds=0.0,
        on_phase=sensor.on_phase, log=quiet,
    )
    joined = " ".join(result.warnings)
    assert "no begin/end markers" in joined
    assert "fewer than 3 measured runs" in joined


def test_a_crashing_workload_is_reported_with_its_output():
    sensor = PhaseSimulatedSensor()
    with pytest.raises(WorkloadError, match="exited with code 3: something went wrong"):
        run_once(fake_workload("--load-seconds", "0.1", "--fail"), sensor, hz=50)


def test_a_missing_metric_is_reported():
    sensor = PhaseSimulatedSensor()
    with pytest.raises(WorkloadError, match="metric was not found"):
        run_benchmark(
            fake_workload("--load-seconds", "0.1", "--work-seconds", "0.2", "--no-score"),
            sensor, hz=50, repeats=1, warmup=0, idle_seconds=0.0, log=quiet,
        )


def test_a_hung_workload_is_stopped_by_the_time_limit():
    sensor = PhaseSimulatedSensor()
    with pytest.raises(WorkloadError, match="time limit"):
        run_once(fake_workload("--load-seconds", "30", timeout_s=0.5), sensor, hz=50)


def test_a_command_that_does_not_exist_is_reported():
    sensor = PhaseSimulatedSensor()
    with pytest.raises(WorkloadError, match="could not start"):
        run_once(Workload(name="ghost", command=["wattlab-no-such-program"]), sensor, hz=50)
