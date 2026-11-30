"""`wattlab doctor`: check this machine before measuring anything.

It answers, in one screen: can the GPU's power be read here, and which of the
bundled workloads can run? Nothing is changed on the machine.
"""

from __future__ import annotations

import importlib
import platform
import shutil
import sys
from dataclasses import dataclass

from wattlab.sensors import NvmlSensor, SensorError

OK, WARN, MISSING = "ok", "warn", "missing"


@dataclass
class Check:
    label: str
    status: str
    detail: str


def _module_version(name: str) -> str | None:
    try:
        module = importlib.import_module(name)
    except Exception:  # an import can fail in many ways (missing DLL, wrong build)
        return None
    return str(getattr(module, "__version__", "installed"))


def run_checks(gpu_index: int = 0) -> tuple[list[Check], list[str]]:
    """Returns the list of checks and a list of plain-language next steps."""
    checks: list[Check] = []
    advice: list[str] = []

    checks.append(Check("Python", OK, f"{platform.python_version()} at {sys.executable}"))
    checks.append(Check("System", OK, platform.platform()))

    # --- the GPU's own power sensor -------------------------------------------
    power_ok = False
    try:
        sensor = NvmlSensor(gpu_index=gpu_index)
    except SensorError as exc:
        text = str(exc)
        if "does not report power" in text:
            checks.append(Check("GPU power sensor", MISSING, text))
            advice.append(
                "This GPU cannot report its own power. Benchmark with --no-sensor and get power "
                "from a wall meter (`wattlab compare`)."
            )
        else:
            checks.append(Check("GPU power sensor", MISSING, text))
            advice.append("No NVIDIA GPU was reachable. You can still try everything with --sim.")
    else:
        try:
            info = sensor.describe()
            watts = sensor.read_watts()
            temp = sensor.read_temp_c()
        finally:
            sensor.close()
        power_ok = True
        gpu_line = str(info.get("gpu"))
        if info.get("driver_version"):
            gpu_line += f", driver {info['driver_version']}"
        if info.get("memory_total_mb"):
            gpu_line += f", {info['memory_total_mb']:,} MB"
        checks.append(Check("GPU", OK, gpu_line))
        checks.append(Check("GPU power sensor", OK, f"reads {watts:.1f} W right now"))
        if info.get("power_limit_watts"):
            checks.append(Check("GPU power limit", OK, f"{info['power_limit_watts']:.0f} W"))
        checks.append(
            Check("GPU temperature", OK if temp is not None else WARN,
                  f"{temp:.0f} C" if temp is not None else "not reported by this GPU")
        )

    # --- what the bundled workloads need ---------------------------------------
    numpy_version = _module_version("numpy")
    checks.append(Check("NumPy", OK if numpy_version else WARN, numpy_version or "not installed (smoke workload)"))

    cuda_ok = False
    torch_version = _module_version("torch")
    if torch_version is None:
        checks.append(Check("PyTorch", MISSING, "not installed (needed by the matmul and LLM workloads)"))
        advice.append("Install the CUDA build of PyTorch from pytorch.org to run the matmul and LLM workloads.")
    else:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
        if cuda_ok:
            checks.append(Check("PyTorch", OK, f"{torch_version}, CUDA ready on {torch.cuda.get_device_name(0)}"))
        else:
            checks.append(Check("PyTorch", WARN, f"{torch_version}, but it cannot see a CUDA GPU (CPU-only build?)"))
            advice.append("PyTorch is installed without CUDA. Reinstall the CUDA build from pytorch.org.")

    transformers_version = _module_version("transformers")
    checks.append(
        Check("transformers", OK if transformers_version else WARN,
              transformers_version or "not installed (needed by the LLM workloads): pip install transformers")
    )
    matplotlib_version = _module_version("matplotlib")
    checks.append(
        Check("matplotlib", OK if matplotlib_version else WARN,
              matplotlib_version or "not installed (charts in the report): pip install matplotlib")
    )
    blender = shutil.which("blender")
    checks.append(
        Check("Blender", OK if blender else WARN,
              blender or "not on PATH (only the Blender workload needs it; put its full path in blender-cycles.toml)")
    )

    if power_ok and cuda_ok:
        advice.append("Ready. Next: wattlab suite workloads")
    elif cuda_ok:
        advice.append("Workloads can run. Next: wattlab suite workloads --no-sensor")
    return checks, advice


def print_checks(checks: list[Check], advice: list[str]) -> None:
    marks = {OK: "[ ok ]", WARN: "[warn]", MISSING: "[ no ]"}
    width = max(len(c.label) for c in checks)
    for check in checks:
        print(f"  {marks[check.status]} {check.label:<{width}}  {check.detail}")
    if advice:
        print()
        for line in advice:
            print(f"  -> {line}")
