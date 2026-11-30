"""A suite: several workloads benchmarked one after another, into one results folder.

    results/<time>/
        suite.json                 index: what ran, what failed, on which system
        matmul-cublas/result.json  one folder per workload, with its raw traces
        llm-gpt2/result.json
        ...

One workload failing (say Blender is not installed) does not stop the others.
The failure is written into suite.json with its reason.
"""

from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from wattlab.config import ConfigError, load_config
from wattlab.runner import PhaseHook, run_benchmark
from wattlab.sensors import PowerSensor
from wattlab.workload import WorkloadError


def run_suite(
    config_paths: list[Path],
    sensor: PowerSensor,
    out_dir: str | Path,
    overrides: dict | None = None,
    on_phase: PhaseHook | None = None,
    log: Callable[[str], None] = print,
) -> dict:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    describe = getattr(sensor, "describe", lambda: {"gpu": sensor.name})
    index: dict = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "platform": f"{platform.platform()} / Python {platform.python_version()}",
        "system": describe(),
        "workloads": [],
    }
    used_names: set[str] = set()

    for number, path in enumerate(config_paths, start=1):
        entry: dict = {"config": str(path)}
        try:
            config = load_config(path)
            workload = config.workload
            settings = config.settings.merged(overrides or {})

            folder = workload.name
            while folder in used_names:  # two configs with the same name must not overwrite each other
                folder += "-again"
            used_names.add(folder)
            entry.update(name=workload.name, folder=folder, domain=config.domain, description=config.description)

            log(f"\n[{number}/{len(config_paths)}] {workload.name}: {config.description}")
            getattr(sensor, "new_workload", lambda name: None)(workload.name)  # simulated sensors vary by workload
            result = run_benchmark(
                workload,
                sensor,
                hz=settings.hz,
                repeats=settings.repeats,
                warmup=settings.warmup,
                idle_seconds=settings.idle_seconds,
                cooldown_seconds=settings.cooldown_seconds,
                out_dir=out_path / folder,
                on_phase=on_phase,
                log=log,
                meta={"description": config.description, "domain": config.domain, "config": path.name},
            )
            entry.update(
                status="ok",
                metric_name=workload.metric_name,
                metric_kind=workload.metric_kind,
                metric_mean=result.summary[workload.metric_name]["mean"],
                mean_watts=result.summary["mean_watts"]["mean"],
                efficiency_mean=result.summary["efficiency"].get("mean"),   # None without a power sensor
                efficiency_cv_percent=result.summary["efficiency"].get("cv_percent"),
                timing_only=result.timing_only,
                warnings=result.warnings,
            )
        except (ConfigError, WorkloadError) as exc:
            entry.setdefault("name", path.stem)
            entry.update(status="failed", reason=str(exc))
            log(f"  FAILED: {str(exc).splitlines()[0]}")

        index["workloads"].append(entry)
        # Rewrite the index after every workload, so a crash later keeps what is done.
        (out_path / "suite.json").write_text(json.dumps(index, indent=2))

    return index
