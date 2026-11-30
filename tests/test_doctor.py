"""Checks for `wattlab doctor`. Run with: pytest"""

from wattlab import doctor
from wattlab.cli import main
from wattlab.sensors import PhaseSimulatedSensor, SensorError


class WorkingSensor:
    name = "Test GPU"

    def __init__(self, gpu_index=0):
        pass

    def describe(self):
        return {"gpu": "Test GPU", "driver_version": "999.1", "memory_total_mb": 4096, "power_limit_watts": 50.0}

    def read_watts(self):
        return 12.5

    def read_temp_c(self):
        return 47.0

    def close(self):
        pass


def by_label(checks):
    return {check.label: check for check in checks}


def test_a_gpu_that_reports_power(monkeypatch):
    monkeypatch.setattr(doctor, "NvmlSensor", WorkingSensor)
    checks, _advice = doctor.run_checks()
    found = by_label(checks)
    assert found["GPU"].detail == "Test GPU, driver 999.1, 4,096 MB"
    assert found["GPU power sensor"].status == doctor.OK
    assert "12.5 W" in found["GPU power sensor"].detail
    assert found["GPU temperature"].detail == "47 C"


def test_a_gpu_without_a_power_sensor_points_to_the_wall_meter(monkeypatch):
    def no_power(gpu_index=0):
        raise SensorError("Laptop GPU does not report power through NVML (Not Supported).")

    monkeypatch.setattr(doctor, "NvmlSensor", no_power)
    checks, advice = doctor.run_checks()
    assert by_label(checks)["GPU power sensor"].status == doctor.MISSING
    assert any("--no-sensor" in line for line in advice)


def test_no_gpu_at_all_points_to_the_simulator(monkeypatch):
    def no_gpu(gpu_index=0):
        raise SensorError("Could not start NVML (library not found).")

    monkeypatch.setattr(doctor, "NvmlSensor", no_gpu)
    checks, advice = doctor.run_checks()
    assert by_label(checks)["GPU power sensor"].status == doctor.MISSING
    assert any("--sim" in line for line in advice)


def test_cli_doctor_always_finishes(capsys):
    assert main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert "Python" in out and "GPU power sensor" in out


def test_simulated_workloads_get_different_but_repeatable_power():
    sensor = PhaseSimulatedSensor()
    levels = {}
    for name in ["matmul-cublas", "llm-gpt2", "blender-cycles"]:
        sensor.new_workload(name)
        levels[name] = sensor.levels["busy"]
        assert 70.0 <= levels[name] < 130.0
    assert len(set(levels.values())) == 3
    sensor.new_workload("llm-gpt2")
    assert sensor.levels["busy"] == levels["llm-gpt2"]
