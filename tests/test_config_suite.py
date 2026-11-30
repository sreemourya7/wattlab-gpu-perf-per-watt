"""Checks for Part 3. Run with: pytest"""

import json
import sys
from pathlib import Path

import pytest

from wattlab.cli import main
from wattlab.config import ConfigError, RunSettings, find_configs, load_config
from wattlab.sensors import PhaseSimulatedSensor
from wattlab.suite import run_suite

ROOT = Path(__file__).resolve().parent.parent
WORKLOADS = ROOT / "workloads"
FAKE = (ROOT / "examples" / "fake_workload.py").as_posix()

FAKE_CONFIG = f"""
name = "fake"
description = "stand-in workload"
domain = "Smoke test"
command = ["{{python}}", "{FAKE}", "--load-seconds", "0.1", "--work-seconds", "0.4"]
metric_name = "mops"

[run]
repeats = 2
warmup = 0
idle_seconds = 0.2
cooldown_seconds = 0
hz = 100
"""


def write(path: Path, text: str) -> Path:
    path.write_text(text)
    return path


def quiet(_message):
    pass


# ---- config files ----------------------------------------------------------

def test_every_bundled_config_loads():
    configs = find_configs([str(WORKLOADS), str(WORKLOADS / "smoke")])
    assert len(configs) >= 6
    for path in configs:
        config = load_config(path)
        assert config.workload.name
        assert config.description
        assert config.workload.metric_kind in ("rate", "count")


def test_the_example_template_is_valid_once_renamed(tmp_path):
    text = (WORKLOADS / "sgemm-custom.toml.example").read_text()
    config = load_config(write(tmp_path / "sgemm-custom.toml", text))
    assert config.workload.name == "sgemm-custom"
    assert config.workload.parse_metric("GFLOPS: 812.375") == 812.375


def test_bundled_metric_patterns_match_what_the_scripts_print():
    assert load_config(WORKLOADS / "matmul-cublas.toml").workload.parse_metric("GFLOPS: 1234.5") == 1234.5
    assert load_config(WORKLOADS / "llm-gpt2.toml").workload.parse_metric("tokens_per_s: 87.25") == 87.25
    assert load_config(WORKLOADS / "blender-cycles.toml").workload.parse_metric("megasamples: 235.930") == 235.93


def test_python_placeholder_and_working_folder(tmp_path):
    config = load_config(write(tmp_path / "w.toml", FAKE_CONFIG))
    assert config.workload.command[0] == sys.executable
    assert config.workload.cwd == str(tmp_path.resolve())
    assert config.settings == RunSettings(repeats=2, warmup=0, idle_seconds=0.2, cooldown_seconds=0, hz=100)


def test_command_line_values_override_the_config_but_unset_ones_do_not():
    base = RunSettings(repeats=7, idle_seconds=9.0)
    merged = base.merged({"repeats": 2, "idle_seconds": None, "hz": None})
    assert merged.repeats == 2
    assert merged.idle_seconds == 9.0
    assert merged.hz == 10.0


@pytest.mark.parametrize(
    "text, message",
    [
        ('command = ["x"]', "missing required field 'name'"),
        ('name = "x"', "missing required field 'command'"),
        ('name = "x"\ncommand = "python run.py"', "list of strings"),
        ('name = "x"\ncommand = ["x"]\nmetric_kind = "speed"', "metric_kind"),
        ('name = "x"\ncommand = ["x"]\ncolour = "red"', "unknown field"),
        ('name = "x"\ncommand = ["x"]\n[run]\nrepeat = 3', "unknown run setting"),
        ('name = "x"\ncommand = [', "not valid TOML"),
    ],
)
def test_config_mistakes_are_explained(tmp_path, text, message):
    with pytest.raises(ConfigError, match=message):
        load_config(write(tmp_path / "bad.toml", text))


def test_missing_config_file_is_explained(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.toml")


def test_find_configs_expands_folders_and_ignores_templates(tmp_path):
    write(tmp_path / "b.toml", FAKE_CONFIG)
    write(tmp_path / "a.toml", FAKE_CONFIG)
    write(tmp_path / "c.toml.example", FAKE_CONFIG)
    assert [p.name for p in find_configs([str(tmp_path)])] == ["a.toml", "b.toml"]


# ---- suite -----------------------------------------------------------------

def test_suite_continues_past_a_failing_workload(tmp_path):
    good = write(tmp_path / "good.toml", FAKE_CONFIG)
    missing_program = write(
        tmp_path / "ghost.toml", 'name = "ghost"\ncommand = ["wattlab-no-such-program"]\n[run]\nidle_seconds = 0\n'
    )
    broken = write(tmp_path / "broken.toml", 'name = "broken"\ncommand = "oops"')
    sensor = PhaseSimulatedSensor(idle_watts=15, loading_watts=40, busy_watts=120)
    out = tmp_path / "out"

    index = run_suite([missing_program, broken, good], sensor, out, on_phase=sensor.on_phase, log=quiet)

    statuses = {entry["name"]: entry["status"] for entry in index["workloads"]}
    assert statuses == {"ghost": "failed", "broken": "failed", "fake": "ok"}
    ok = index["workloads"][2]
    busy = sensor.levels["busy"]                 # the suite gives each simulated workload its own level
    assert 70.0 <= busy < 130.0
    assert ok["mean_watts"] == pytest.approx(busy, rel=0.12)    # a 0.4 s section: edges matter
    assert ok["efficiency_mean"] == pytest.approx(ok["metric_mean"] / ok["mean_watts"], rel=0.02)
    assert index["system"]["simulated"] is True

    saved = json.loads((out / "suite.json").read_text())
    assert [e["status"] for e in saved["workloads"]] == ["failed", "failed", "ok"]
    result = json.loads((out / "fake" / "result.json").read_text())
    assert result["meta"]["domain"] == "Smoke test"
    assert result["system"]["simulated"] is True
    # After a failure the simulated card must be back at idle, not stuck "loading".
    assert sensor.read_watts() == 15


def test_suite_keeps_two_configs_with_the_same_name_apart(tmp_path):
    first = write(tmp_path / "one.toml", FAKE_CONFIG)
    second = write(tmp_path / "two.toml", FAKE_CONFIG)
    sensor = PhaseSimulatedSensor()
    index = run_suite([first, second], sensor, tmp_path / "out", on_phase=sensor.on_phase, log=quiet)
    assert [e["folder"] for e in index["workloads"]] == ["fake", "fake-again"]
    assert (tmp_path / "out" / "fake-again" / "result.json").exists()


# ---- command line ----------------------------------------------------------

def test_cli_run_with_config_and_override(tmp_path, capsys):
    config = write(tmp_path / "w.toml", FAKE_CONFIG)
    out = tmp_path / "out"
    code = main(["run", "--sim", "--config", str(config), "--repeats", "1", "--out", str(out)])
    assert code == 0
    result = json.loads((out / "result.json").read_text())
    assert len(result["runs"]) == 1          # --repeats 1 beat the config's repeats = 2
    assert result["idle_seconds"] == 0.2     # not given on the command line, so the config's value stayed
    assert "Summary over 1 measured run" in capsys.readouterr().out


def test_cli_run_with_a_plain_command(tmp_path):
    out = tmp_path / "out"
    code = main([
        "run", "--sim", "--name", "plain", "--metric-name", "mops", "--repeats", "1", "--warmup", "0",
        "--idle-seconds", "0.1", "--out", str(out), "--",
        sys.executable, FAKE, "--load-seconds", "0.1", "--work-seconds", "0.3",
    ])
    assert code == 0
    assert json.loads((out / "result.json").read_text())["workload"]["name"] == "plain"


def test_cli_reports_config_problems_without_a_traceback(tmp_path, capsys):
    code = main(["run", "--sim", "--config", str(tmp_path / "nope.toml")])
    assert code == 2
    assert "Config problem" in capsys.readouterr().err


def test_cli_suite_fails_only_when_everything_failed(tmp_path):
    ghost = write(tmp_path / "ghost.toml", 'name = "ghost"\ncommand = ["wattlab-no-such-program"]\n[run]\nidle_seconds = 0\n')
    assert main(["suite", "--sim", str(ghost), "--out", str(tmp_path / "a")]) == 1
    good = write(tmp_path / "good.toml", FAKE_CONFIG)
    assert main(["suite", "--sim", str(ghost), str(good), "--out", str(tmp_path / "b")]) == 0


def test_numpy_matmul_workload_end_to_end(tmp_path):
    pytest.importorskip("numpy")
    out = tmp_path / "out"
    code = main([
        "run", "--sim", "--config", str(WORKLOADS / "smoke" / "matmul-numpy.toml"),
        "--repeats", "1", "--warmup", "0", "--idle-seconds", "0.1", "--out", str(out),
    ])
    assert code == 0
    result = json.loads((out / "result.json").read_text())
    run = result["runs"][0]
    assert run["used_markers"] is True
    assert run["metric_value"] > 0
    assert run["window_s"] == pytest.approx(6.0, abs=0.5)
