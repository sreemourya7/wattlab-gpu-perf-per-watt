"""Checks for Part 4. Run with: pytest"""

import json
import sys
from datetime import datetime
from pathlib import Path

import pytest

from wattlab.cli import main
from wattlab.meter import (
    MeterError,
    MeterLog,
    compare,
    estimate_clock_offset,
    load_benchmarks,
    load_meter_csv,
    parse_time,
    synthesize_meter_log,
)
from wattlab.runner import run_benchmark
from wattlab.sensors import NullSensor, PhaseSimulatedSensor
from wattlab.stats import correlation, linear_fit
from wattlab.workload import Workload

FAKE = str(Path(__file__).resolve().parent.parent / "examples" / "fake_workload.py")

# The made-up machine used throughout: these are the "true" values the
# comparison has to recover.
GPU_IDLE, GPU_BUSY = 15.0, 120.0
BASE, CPU_EXTRA, ADAPTER = 30.0, 12.0, 0.88
WALL_IDLE = BASE + GPU_IDLE / ADAPTER
WALL_BUSY = BASE + (GPU_BUSY + CPU_EXTRA) / ADAPTER


def quiet(_message):
    pass


def benchmark(folder, sensor=None, work_seconds="3", repeats=2, name="fake"):
    """Run the stand-in workload and save its results, like `wattlab run` does."""
    sensor = sensor or PhaseSimulatedSensor(idle_watts=GPU_IDLE, loading_watts=GPU_IDLE, busy_watts=GPU_BUSY)
    workload = Workload(
        name=name, metric_name="mops",
        command=[sys.executable, FAKE, "--load-seconds", "0.3", "--work-seconds", work_seconds],
    )
    run_benchmark(
        workload, sensor, hz=20, repeats=repeats, warmup=0, idle_seconds=3.0, cooldown_seconds=1.5,
        out_dir=folder, on_phase=getattr(sensor, "on_phase", None), log=quiet,
    )
    return folder


def fake_meter(folder, **options):
    settings = dict(
        base_watts=BASE, cpu_extra_watts=CPU_EXTRA, adapter_efficiency=ADAPTER,
        gpu_idle_watts=GPU_IDLE, gpu_busy_watts=GPU_BUSY, interval_s=0.5, clock_offset_s=3.0,
    )
    settings.update(options)
    return synthesize_meter_log(folder, **settings)


@pytest.fixture(scope="module")
def saved_run(tmp_path_factory):
    return benchmark(tmp_path_factory.mktemp("bench"))


@pytest.fixture(scope="module")
def saved_timing_only_run(tmp_path_factory):
    return benchmark(tmp_path_factory.mktemp("bench-nosensor"), sensor=NullSensor())


# ---- small pieces -----------------------------------------------------------

def test_correlation_and_line_fit_on_known_data():
    assert correlation([1, 2, 3, 4], [2, 4, 6, 8]) == pytest.approx(1.0)
    assert correlation([1, 2, 3, 4], [8, 6, 4, 2]) == pytest.approx(-1.0)
    assert correlation([1, 2, 3], [5, 5, 5]) == 0.0
    fit = linear_fit([0, 10, 20, 30], [5, 17, 29, 41])       # y = 5 + 1.2x exactly
    assert fit["slope"] == pytest.approx(1.2)
    assert fit["intercept"] == pytest.approx(5.0)
    assert fit["r_squared"] == pytest.approx(1.0)
    assert linear_fit([3, 3, 3], [1, 2, 3]) is None


def test_meter_average_is_time_weighted_with_estimated_edges():
    # Readings every 10 s: 40, 40, 100, 100 W.
    log = MeterLog([0, 10, 20, 30], [40, 40, 100, 100])
    assert log.watts_at(15) == pytest.approx(70.0)
    mean, inside = log.mean_watts(0, 10)
    assert mean == pytest.approx(40.0) and inside == 0
    # 15 s -> 25 s: climbs 70 -> 100 for 5 s (average 85), then flat 100 for 5 s.
    mean, inside = log.mean_watts(15, 25)
    assert mean == pytest.approx((85 * 5 + 100 * 5) / 10)
    assert inside == 1


def test_meter_log_sorts_rows_and_reports_its_interval():
    log = MeterLog([20, 0, 10], [3, 1, 2])
    assert log.times == [0, 10, 20] and log.watts == [1, 2, 3]
    assert log.median_interval_s() == 10
    assert log.shifted(5).times == [5, 15, 25]
    assert log.covers(0, 20) and not log.covers(-1, 20)


@pytest.mark.parametrize(
    "text, fmt, expected",
    [
        ("1700000000.5", "auto", 1700000000.5),
        ("1700000000500", "auto", 1700000000.5),      # milliseconds
        ("12.5", "elapsed", 12.5),
        ("2026-12-01T14:03:20", "auto", datetime(2026, 12, 1, 14, 3, 20).timestamp()),
        ("2026-12-01 14:03:20", "auto", datetime(2026, 12, 1, 14, 3, 20).timestamp()),
        ("12/01/2026 02:03:20 PM", "auto", datetime(2026, 12, 1, 14, 3, 20).timestamp()),
        ("01.12.2026 14:03:20", "%d.%m.%Y %H:%M:%S", datetime(2026, 12, 1, 14, 3, 20).timestamp()),
    ],
)
def test_time_formats(text, fmt, expected):
    assert parse_time(text, fmt) == pytest.approx(expected)


def test_csv_with_named_columns_in_any_order(tmp_path):
    path = tmp_path / "plug.csv"
    path.write_text(
        "Voltage (V),Power (W),Timestamp\n"
        "120.1,45.5,2026-12-01 14:03:20\n"
        "120.0,46.5,2026-12-01 14:03:21\n"
        "bad row\n"
        "119.9,99.0,2026-12-01 14:03:22\n"
    )
    log = load_meter_csv(path)
    assert log.watts == [45.5, 46.5, 99.0]
    assert log.times[1] - log.times[0] == pytest.approx(1.0)


def test_csv_without_header_semicolons_and_milliwatts(tmp_path):
    path = tmp_path / "raw.csv"
    path.write_text("1700000000;45000\n1700000001;46000\n")
    log = load_meter_csv(path, watts_scale=0.001)
    assert log.times == [1700000000.0, 1700000001.0]
    assert log.watts == [45.0, 46.0]


def test_elapsed_log_needs_a_start_time(tmp_path):
    path = tmp_path / "elapsed.csv"
    path.write_text("seconds,watts\n0,40\n1,41\n2,42\n")
    with pytest.raises(MeterError, match="--meter-start"):
        load_meter_csv(path, time_format="elapsed")
    log = load_meter_csv(path, time_format="elapsed", start_unix=1_700_000_000.0)
    assert log.times == [1_700_000_000.0, 1_700_000_001.0, 1_700_000_002.0]


def test_unreadable_logs_are_explained(tmp_path):
    with pytest.raises(MeterError, match="not found"):
        load_meter_csv(tmp_path / "nope.csv")
    path = tmp_path / "junk.csv"
    path.write_text("time,watts\nhello,world\n")
    with pytest.raises(MeterError, match="fewer than 2 usable rows"):
        load_meter_csv(path)
    with pytest.raises(MeterError, match="no watts column"):
        load_meter_csv(path, watts_col="amps")


def test_clock_offset_is_recovered_from_shapes_alone():
    # A square pulse on the PC's clock from t=100 to t=130 ...
    ref_times = [float(t) for t in range(60, 181)]
    ref_values = [120.0 if 100 <= t <= 130 else 15.0 for t in ref_times]
    # ... seen by a meter whose clock is 7.5 s behind (so its pulse is at 92.5..122.5).
    meter_times = [t * 0.5 for t in range(0, 500)]
    meter = MeterLog(meter_times, [170.0 if 92.5 <= t <= 122.5 else 47.0 for t in meter_times])
    offset, score, ambiguous = estimate_clock_offset(meter, ref_times, ref_values, search_s=20, step_s=0.25)
    assert offset == pytest.approx(7.5, abs=0.5)
    assert score > 0.95
    assert not ambiguous


def test_a_shift_that_leaves_the_meter_not_covering_the_benchmark_is_never_chosen():
    # A regular cycle (2 s busy, 1 s pause, five times) looks the same one cycle later.
    # The meter log only just covers the benchmark, so the one-cycle-late shift would
    # run off its end and must be ruled out.
    def busy(t):
        return 10.0 <= t < 25.0 and (t - 10.0) % 3.0 < 2.0

    ref_times = [8.0 + 0.1 * i for i in range(190)]                 # 8 s .. 27 s on the PC's clock
    ref_values = [120.0 if busy(t) else 15.0 for t in ref_times]
    meter_times = [5.0 + 0.25 * i for i in range(89)]                # 5 s .. 27 s on the meter's clock
    meter = MeterLog(meter_times, [170.0 if busy(t + 1.0) else 47.0 for t in meter_times])   # meter is 1 s behind
    offset, _score, _ambiguous = estimate_clock_offset(meter, ref_times, ref_values, search_s=10, step_s=0.25)
    assert offset == pytest.approx(1.0, abs=0.3)


def test_a_repeating_pattern_with_room_to_slide_is_reported_as_ambiguous():
    def busy(t):
        return (t % 3.0) < 2.0                                       # the cycle never stops

    ref_times = [30.0 + 0.1 * i for i in range(150)]
    ref_values = [120.0 if busy(t) else 15.0 for t in ref_times]
    meter_times = [0.25 * i for i in range(400)]                     # a long log: every shift stays covered
    meter = MeterLog(meter_times, [170.0 if busy(t) else 47.0 for t in meter_times])
    _offset, score, ambiguous = estimate_clock_offset(meter, ref_times, ref_values, search_s=10, step_s=0.25)
    assert score > 0.9
    assert ambiguous


# ---- full comparison on a saved benchmark ------------------------------------

def test_comparison_recovers_the_made_up_machine(saved_run):
    report = compare(saved_run, fake_meter(saved_run), adapter_efficiency=ADAPTER, save=False)
    info = report["meter"]
    assert info["offset_method"] == "auto"
    assert info["clock_offset_s"] == pytest.approx(3.0, abs=0.5)   # the fake meter's clock was 3 s behind
    assert info["offset_correlation"] > 0.9

    item = report["workloads"][0]
    assert item["idle"]["wall_watts"] == pytest.approx(WALL_IDLE, rel=0.02)
    assert item["idle"]["sensor_watts"] == pytest.approx(GPU_IDLE)
    for run in item["runs"]:
        assert run["wall_mean_watts"] == pytest.approx(WALL_BUSY, rel=0.04)
        assert run["sensor_delta_watts"] == pytest.approx(GPU_BUSY - GPU_IDLE, rel=0.04)
        # True share: GPU rise / wall rise = 105 / ((105 + 12) / 0.88) = 0.79
        true_share = (GPU_BUSY - GPU_IDLE) / (WALL_BUSY - WALL_IDLE)
        assert run["sensor_share_of_wall_delta"] == pytest.approx(true_share, rel=0.06)
        # After adapter losses, what is left over is the extra CPU power (12 W).
        assert run["non_gpu_delta_watts"] == pytest.approx(CPU_EXTRA, abs=6.0)
        assert run["system_efficiency"] == pytest.approx(run["metric_value"] / run["wall_mean_watts"])
        assert run["system_efficiency"] < run["metric_value"] / run["sensor_mean_watts"]  # the wall sees more power
    assert not any("cannot be physically right" in w for w in item["warnings"])


def test_a_given_offset_is_used_as_is(saved_run):
    report = compare(saved_run, fake_meter(saved_run), clock_offset=3.0, save=False)
    assert report["meter"]["offset_method"] == "given"
    assert report["meter"]["guard_s"] == pytest.approx(1.0)
    assert report["workloads"][0]["runs"][0]["wall_mean_watts"] == pytest.approx(WALL_BUSY, rel=0.02)


def test_the_guard_removes_the_smear_at_the_edges(saved_run):
    # With no guard, a reading every 0.5 s blurs both ends of a 3 s section and
    # the average comes out low. Leaving the ends out fixes it.
    blurred = compare(saved_run, fake_meter(saved_run), clock_offset=3.0, guard_s=0.0, save=False)
    guarded = compare(saved_run, fake_meter(saved_run), clock_offset=3.0, guard_s=0.6, save=False)
    low = blurred["workloads"][0]["runs"][0]["wall_mean_watts"]
    good = guarded["workloads"][0]["runs"][0]["wall_mean_watts"]
    assert low < WALL_BUSY * 0.985
    assert good == pytest.approx(WALL_BUSY, rel=0.005)


def test_a_wrong_offset_gives_a_visibly_wrong_answer(saved_run):
    # Shifting by 20 s lines the busy sections up with idle time. The result must not look fine.
    report = compare(saved_run, fake_meter(saved_run, clock_offset_s=0.0), clock_offset=-2.5, save=False)
    wrong = report["workloads"][0]["runs"][0]["wall_mean_watts"]
    assert wrong < WALL_BUSY * 0.9


def test_comparison_files_are_written(tmp_path):
    folder = benchmark(tmp_path / "bench", work_seconds="1.5", repeats=1)
    compare(folder, fake_meter(folder))
    saved = json.loads((folder / "comparison.json").read_text())
    assert saved["name"] == "fake"
    assert saved["meter"]["source"] == "simulated meter"
    assert len(saved["runs"]) == 1


def test_meter_that_does_not_cover_the_benchmark_is_rejected(saved_run):
    log = fake_meter(saved_run, clock_offset_s=0.0)
    half = len(log.times) // 2
    partial = MeterLog(log.times[:half], log.watts[:half])
    with pytest.raises(MeterError, match="does not cover"):
        compare(saved_run, partial, clock_offset=0.0, save=False)


def test_a_slow_meter_is_flagged(saved_run):
    report = compare(saved_run, fake_meter(saved_run, interval_s=2.0), clock_offset=3.0, save=False)
    assert any("logs too slowly" in w for w in report["workloads"][0]["warnings"])


def test_hand_read_values_work_without_a_log(saved_run):
    report = compare(saved_run, manual_idle_watts=47.0, manual_busy_watts=180.0, save=False)
    run = report["workloads"][0]["runs"][0]
    assert run["wall_delta_watts"] == pytest.approx(133.0)
    assert run["sensor_share_of_wall_delta"] == pytest.approx(run["sensor_delta_watts"] / 133.0)
    with pytest.raises(MeterError, match="--manual-idle"):
        compare(saved_run, manual_idle_watts=47.0, save=False)


# ---- a GPU with no power sensor ----------------------------------------------

def test_timing_only_benchmark_records_times_but_no_power(saved_timing_only_run):
    result = json.loads((saved_timing_only_run / "result.json").read_text())
    assert result["timing_only"] is True
    run = result["runs"][0]
    assert run["efficiency"] is None and run["mean_watts"] == 0.0
    assert run["metric_value"] > 0
    assert run["window_end_s"] - run["window_start_s"] == pytest.approx(3.0, abs=0.3)
    assert any("no power sensor" in w for w in result["warnings"])


def test_wall_meter_supplies_the_power_for_a_timing_only_benchmark(saved_timing_only_run):
    report = compare(saved_timing_only_run, fake_meter(saved_timing_only_run), save=False)
    # With no sensor trace, the clocks are aligned using only "busy / not busy".
    assert report["meter"]["clock_offset_s"] == pytest.approx(3.0, abs=0.75)
    item = report["workloads"][0]
    assert item["timing_only"] is True
    assert item["idle"]["sensor_watts"] is None
    for run in item["runs"]:
        assert run["wall_mean_watts"] == pytest.approx(WALL_BUSY, rel=0.05)
        assert "sensor_delta_watts" not in run
        assert run["system_efficiency"] == pytest.approx(run["metric_value"] / run["wall_mean_watts"])
        assert run["system_efficiency_net"] > run["system_efficiency"]


# ---- suites and the command line ----------------------------------------------

def test_suite_comparison_fits_a_line_across_different_power_levels(tmp_path):
    suite = tmp_path / "suite"
    entries = []
    for name, busy in [("low", 60.0), ("mid", 90.0), ("high", 120.0)]:
        sensor = PhaseSimulatedSensor(idle_watts=GPU_IDLE, loading_watts=GPU_IDLE, busy_watts=busy)
        benchmark(suite / name, sensor=sensor, work_seconds="2", repeats=1, name=name)
        entries.append({"name": name, "folder": name, "status": "ok"})
    (suite / "suite.json").write_text(json.dumps({"workloads": entries}))
    assert [b.name for b in load_benchmarks(suite)] == ["low", "mid", "high"]

    report = compare(suite, fake_meter(suite, interval_s=0.25))
    fit = report["wall_vs_sensor_fit"]
    # The made-up adapter is 88% efficient, so 1 W more at the GPU is 1/0.88 = 1.14 W more at the wall.
    assert fit["slope"] == pytest.approx(1 / ADAPTER, rel=0.08)
    assert fit["r_squared"] > 0.98
    assert (suite / "suite-comparison.json").exists()
    assert (suite / "mid" / "comparison.json").exists()


def test_cli_fake_meter_then_compare(tmp_path, capsys):
    folder = benchmark(tmp_path / "bench", work_seconds="2", repeats=1)
    csv_path = tmp_path / "meter.csv"
    assert main(["fake-meter", str(folder), "--out", str(csv_path), "--interval", "0.5", "--noise", "0"]) == 0
    assert main(["compare", str(folder), "--meter-csv", str(csv_path)]) == 0
    out = capsys.readouterr().out
    assert "not a measurement" in out
    assert "Clock offset: +3." in out or "Clock offset: +2." in out
    assert "GPU sensor accounts for" in out
    assert (folder / "comparison.json").exists()


def test_cli_explains_meter_problems(tmp_path, capsys):
    folder = benchmark(tmp_path / "bench", work_seconds="1", repeats=1)
    assert main(["compare", str(folder)]) == 2
    assert main(["compare", str(tmp_path / "nowhere"), "--manual-idle", "40", "--manual-busy", "90"]) == 2
    assert "Meter problem" in capsys.readouterr().err


def test_cli_no_sensor_run(tmp_path, capsys):
    out = tmp_path / "out"
    code = main([
        "run", "--no-sensor", "--name", "ns", "--metric-name", "mops", "--repeats", "1", "--warmup", "0",
        "--idle-seconds", "0.2", "--out", str(out), "--",
        sys.executable, FAKE, "--load-seconds", "0.1", "--work-seconds", "0.4",
    ])
    assert code == 0
    text = capsys.readouterr().out
    assert "timing only" in text and "mean power" not in text
    assert json.loads((out / "result.json").read_text())["timing_only"] is True
