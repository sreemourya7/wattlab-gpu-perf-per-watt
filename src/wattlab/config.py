"""Workload config files: describe a benchmark once, run it the same way every time.

A config is a small TOML file. Example:

    name = "matmul-cublas"
    description = "FP32 matrix multiply through PyTorch"
    domain = "AI / HPC kernel"
    command = ["{python}", "matmul.py", "--backend", "torch", "--seconds", "30"]
    metric_name = "gflops"
    metric_regex = 'GFLOPS:\\s*([0-9.eE+-]+)'
    metric_kind = "rate"

    [run]
    repeats = 5
    idle_seconds = 10

Two conveniences:
    {python}  is replaced by the Python that is running wattlab, so the workload
              uses the same virtual environment (and the same PyTorch) as the tool.
    The command runs from the folder the config file lives in, so script paths
    in the command are written relative to the config.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, fields
from pathlib import Path

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

from wattlab.workload import Workload


class ConfigError(ValueError):
    """The config file is missing, unreadable, or has a wrong field."""


@dataclass
class RunSettings:
    """How a benchmark is carried out. These are the defaults."""

    repeats: int = 5
    warmup: int = 1
    idle_seconds: float = 5.0
    cooldown_seconds: float = 2.0
    hz: float = 10.0

    def merged(self, overrides: dict) -> "RunSettings":
        """A copy with some values replaced. Entries that are None are ignored."""
        known = {f.name for f in fields(self)}
        unknown = set(overrides) - known
        if unknown:
            raise ConfigError(f"unknown run setting(s): {', '.join(sorted(unknown))}")
        values = {f.name: getattr(self, f.name) for f in fields(self)}
        values.update({k: v for k, v in overrides.items() if v is not None})
        return RunSettings(**values)


@dataclass
class WorkloadConfig:
    workload: Workload
    settings: RunSettings
    description: str = ""
    domain: str = ""
    path: Path | None = None


WORKLOAD_KEYS = {
    "name", "command", "metric_name", "metric_regex", "metric_kind",
    "begin_marker", "end_marker", "timeout_s", "env",
}
OTHER_KEYS = {"description", "domain", "run"}


def load_config(path: str | Path) -> WorkloadConfig:
    path = Path(path)
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ConfigError(f"config file not found: {path}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path} is not valid TOML: {exc}") from exc

    unknown = set(data) - WORKLOAD_KEYS - OTHER_KEYS
    if unknown:
        raise ConfigError(f"{path}: unknown field(s): {', '.join(sorted(unknown))}")
    for required in ("name", "command"):
        if required not in data:
            raise ConfigError(f"{path}: missing required field '{required}'")
    command = data["command"]
    if not isinstance(command, list) or not all(isinstance(part, str) for part in command):
        raise ConfigError(f"{path}: 'command' must be a list of strings, one per argument")

    workload_fields = {k: data[k] for k in WORKLOAD_KEYS if k in data}
    workload_fields["command"] = [sys.executable if part == "{python}" else part for part in command]
    workload_fields["cwd"] = str(path.resolve().parent)
    try:
        workload = Workload(**workload_fields)
        settings = RunSettings().merged(data.get("run", {}))
    except (ValueError, TypeError) as exc:
        raise ConfigError(f"{path}: {exc}") from exc

    return WorkloadConfig(
        workload=workload,
        settings=settings,
        description=data.get("description", ""),
        domain=data.get("domain", ""),
        path=path,
    )


def find_configs(targets: list[str]) -> list[Path]:
    """Turn a mix of files and folders into a sorted list of config files."""
    found: list[Path] = []
    for target in targets:
        p = Path(target)
        if p.is_dir():
            found.extend(sorted(p.glob("*.toml")))
        else:
            found.append(p)
    return found
