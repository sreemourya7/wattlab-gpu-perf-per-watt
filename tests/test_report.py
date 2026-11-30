"""Checks for Part 5. Run with: pytest"""

import json
import sys
from pathlib import Path

import pytest

from wattlab import report as report_module
from wattlab.cli import main
from wattlab.meter import compare, load_benchmarks, synthesize_meter_log
from wattlab.report import Entry, build_report, findings, fmt, head_to_head_groups, pct, table
from wattlab.runner import run_benchmark
from wattlab.sensors import NullSensor, PhaseSimulatedSensor
from wattlab.workload import Workload

FAKE = str(Path(__file__).resolve().parent.parent / "examples" / "fake_workload.py")
ADAPTER = 0.88


def quiet(_message):
    pass


def benchmark(folder, name, busy_watts=120.0, sensor=None, metric_name="mops", repeats=2):
    sensor = sensor or PhaseSimulatedSensor(idle_watts=15.0, loading_watts=30.0, busy_watts=busy_watts)
    workload = Workload(
        name=name, metric_name=metric_name,
        command=[sys.executable, FAKE, "--load-seconds", "0.2", "--work-seconds", "2.5"],
    )
    run_benchmark(
        workload, sensor, hz=20, repeats=repeats, warmup=0, idle_seconds=2.5, cooldown_seconds=1.2,
        out_dir=folder, on_phase=getattr(sensor, "on_phase", None), log=quiet,
        meta={"description": f"{name} description", "domain": "Smoke test"},
    )
    return sensor


@pytest.fixture(scope="module")
def suite(tmp_path_factory):
    """Three workloads at different power levels, one that failed, and a wall-meter comparison."""
    folder = tmp_path_factory.mktemp("suite")
    entries = []
    sensor = None
    for name, busy in [("low", 60.0), ("mid", 90.0), ("high", 120.0)]:
        sensor = benchmark(folder / name, name, busy_watts=busy)
        entries.append({"name": name, "folder": name, "status": "ok"})
    entries.append({"name": "blender-cycles", "status": "failed", "reason": "could not start 'blender'\nmore detail"})
    index = {
        "started_at_utc": "2026-12-01T10:00:00+00:00",
        "platform": "TestOS / Python 3",
        "system": sensor.describe(),
        "workloads": entries,
    }
    (folder / "suite.json").write_text(json.dumps(index))
    meter = synthesize_meter_log(folder, adapter_efficiency=ADAPTER, interval_s=0.25)
    compare(folder, meter)
    return folder


# ---- formatting ---------------------------------------------------------------

@pytest.mark.parametrize(
    "value, expected",
    [(None, "–"), (0, "0"), (0.27469, "0.275"), (3.7351, "3.74"), (47.13, "47.1"),
     (118.87, "119"), (1234.5, "1,234"), (0.000123456, "0.000123")],
)
def test_number_formatting(value, expected):
    assert fmt(value) == expected


def test_percent_and_table_formatting():
    assert pct(None) == "–"
    assert pct(12.345) == "12.3%"
    assert pct(12.345, 0) == "12%"
    text = table(["Name", "Watts"], [["a", "1"], ["b", "22"]], "lr")
    assert text.splitlines() == ["| Name | Watts |", "| --- | ---: |", "| a | 1 |", "| b | 22 |"]


# ---- a single benchmark, no meter, no charts -----------------------------------

def test_single_benchmark_report_without_charts(tmp_path):
    benchmark(tmp_path / "one", "solo")
    path = build_report(tmp_path / "one", charts=False, title="Solo run")
    text = path.read_text(encoding="utf-8")
    assert path.name == "report.md"
    assert text.startswith("# Solo run")
    assert "**Simulated data.** The power sensor in this report was simulated." in text
    assert "| solo | Smoke test | 2 |" in text
    assert "mops per watt" in text
    assert "## Method" in text
    assert "## GPU sensor against the wall meter" not in text      # no meter was used
    assert "## Head to head" not in text                           # nothing to compare with
    assert "![" not in text and not (tmp_path / "one" / "charts").exists()
    assert "fewer than 3 measured runs" in text                     # the tool's own caveat is carried over


# ---- a full suite with a wall meter ----------------------------------------------

def test_suite_report_has_every_section_and_chart(suite):
    path = build_report(suite)
    text = path.read_text(encoding="utf-8")
    for heading in ["## Test system", "## Findings", "## Results", "## Head to head",
                    "## GPU sensor against the wall meter", "## Repeatability and power traces",
                    "## Measurement notes", "## Method"]:
        assert heading in text, heading
    assert "The power sensor and wall meter in this report were simulated." in text
    assert "simulated meter (simulated)" in text
    assert "**blender-cycles** did not run: could not start 'blender'" in text
    assert "more detail" not in text                                # only the first line of a failure reason
    for name in ["head-to-head.png", "wall-vs-sensor.png", "spread.png", "power-traces.png"]:
        chart = suite / "charts" / name
        assert chart.exists() and chart.stat().st_size > 5000, name
        assert f"(charts/{name})" in text


def test_findings_are_worked_out_from_the_numbers(suite):
    entries = [Entry(b) for b in load_benchmarks(suite)]
    comparison = json.loads((suite / "suite-comparison.json").read_text())
    lines = findings(entries, comparison)
    joined = "\n".join(lines)

    # Same work at less power is more efficient, so the ranking must be low > mid > high.
    group = head_to_head_groups(entries)[0]
    assert [e.name for e in group] == ["low", "mid", "high"]
    ratio = group[0].best_efficiency / group[2].best_efficiency
    assert f"**low** delivered {fmt(ratio)}× the mops per watt of **high**" in joined

    # The made-up adapter is 88% efficient: 1 W at the GPU is 1/0.88 = 1.14 W at the wall.
    slope = comparison["wall_vs_sensor_fit"]["slope"]
    assert slope == pytest.approx(1 / ADAPTER, rel=0.08)
    assert f"appeared as {slope:.2f} W at the wall" in joined
    assert "treat this slope as rough" not in joined               # 45 W to 105 W is a wide enough range

    narrow = dict(comparison["wall_vs_sensor_fit"], sensor_min_watts=97.0, sensor_max_watts=109.0)
    rough = "\n".join(findings(entries, {"wall_vs_sensor_fit": narrow}))
    assert "narrow range of GPU power (97 to 109 W above idle), so treat this slope as rough" in rough

    # Idle is the biggest share of the lowest-power workload: 15 W of about 60 W.
    low = next(e for e in entries if e.name == "low")
    assert low.idle_share == pytest.approx(25.0, abs=2.0)
    assert "Idle power was 25% of the power drawn during **low**, the largest share of any workload" in joined
    assert "Run-to-run spread in efficiency was at most" in joined


def test_results_table_matches_the_saved_json(suite):
    text = build_report(suite, charts=False).read_text(encoding="utf-8")
    result = json.loads((suite / "mid" / "result.json").read_text())
    watts = result["summary"]["mean_watts"]["mean"]
    efficiency = result["summary"]["efficiency"]["mean"]
    row = next(line for line in text.splitlines() if line.startswith("| mid | Smoke test |"))
    assert f"{fmt(watts)} W" in row
    assert f"{fmt(efficiency)} mops per watt" in row


def test_report_can_be_written_somewhere_else(suite, tmp_path):
    path = build_report(suite, out_dir=tmp_path / "elsewhere", charts=False)
    assert path == tmp_path / "elsewhere" / "report.md"
    assert path.exists()


def test_missing_chart_library_is_explained(suite, tmp_path, monkeypatch):
    monkeypatch.setattr(report_module, "_pyplot", lambda: None)
    text = build_report(suite, out_dir=tmp_path).read_text(encoding="utf-8")
    assert "Charts were skipped because matplotlib is not installed" in text
    assert "![" not in text
    assert "## Results" in text                                     # the tables are still there


# ---- a GPU with no power sensor ---------------------------------------------------

def test_timing_only_report_uses_the_wall_meter_for_power(tmp_path):
    folder = tmp_path / "suite"
    entries = []
    for name in ["first", "second"]:
        benchmark(folder / name, name, sensor=NullSensor())
        entries.append({"name": name, "folder": name, "status": "ok"})
    (folder / "suite.json").write_text(json.dumps({"system": NullSensor().describe(), "workloads": entries}))
    compare(folder, synthesize_meter_log(folder, interval_s=0.25))

    text = build_report(folder).read_text(encoding="utf-8")
    row = next(line for line in text.splitlines() if line.startswith("| first | Smoke test |"))
    assert row.count("–") == 4                                      # no GPU power, energy or efficiency columns
    assert "none (timing only)" in text
    assert "W (wall)" in text                                       # head to head falls back to wall power
    assert "Run-to-run spread in score was at most" in text
    assert "no power sensor was used" in text
    assert (folder / "charts" / "spread.png").exists()
    assert not (folder / "charts" / "power-traces.png").exists()    # there is no sensor trace to draw
    assert not (folder / "charts" / "wall-vs-sensor.png").exists()  # and no sensor rise to compare


# ---- command line -------------------------------------------------------------------

def test_cli_report(suite, tmp_path, capsys):
    assert main(["report", str(suite), "--out", str(tmp_path / "r"), "--title", "From the CLI"]) == 0
    out = capsys.readouterr().out
    assert "report.md" in out and "Charts:" in out
    assert (tmp_path / "r" / "report.md").read_text(encoding="utf-8").startswith("# From the CLI")
    assert main(["report", str(tmp_path / "nothing-here")]) == 2
