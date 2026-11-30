"""A workload: the thing we benchmark, described so the runner can launch it.

A workload is any program that
    1. does some GPU work, and
    2. prints one number saying how well it did (its "metric").

Optionally it also prints two marker lines around the part worth measuring,
so that start-up work (loading a model, compiling shaders) is left out.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

RATE = "rate"    # the metric is "units per second"  (GFLOPS, tokens/s, frames/s)
COUNT = "count"  # the metric is "total units done"  (tokens generated, frames rendered)


def efficiency_unit(metric_name: str, metric_kind: str) -> str:
    """How to write an efficiency figure: speed per watt, or work per joule."""
    return f"{metric_name} per watt" if metric_kind == RATE else f"{metric_name} per joule"


class WorkloadError(RuntimeError):
    """The workload crashed, timed out, or did not print its metric."""


@dataclass
class Workload:
    name: str
    command: list[str]
    metric_name: str = "score"
    # The first capture group must be the number. The last match in the output wins.
    metric_regex: str = r"score\s*[:=]\s*([0-9][0-9.eE+-]*)"
    metric_kind: str = RATE
    begin_marker: str = "WATTLAB_BEGIN"
    end_marker: str = "WATTLAB_END"
    cwd: str | None = None
    timeout_s: float | None = None
    env: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.metric_kind not in (RATE, COUNT):
            raise ValueError(f"metric_kind must be '{RATE}' or '{COUNT}', not {self.metric_kind!r}")
        if not self.command:
            raise ValueError("the workload needs a command to run")
        re.compile(self.metric_regex)  # fail now if the pattern is broken

    def parse_metric(self, output: str) -> float | None:
        """Find the metric in the workload's printed output."""
        matches = re.findall(self.metric_regex, output)
        if not matches:
            return None
        last = matches[-1]
        if isinstance(last, tuple):  # pattern had several groups; the first is the number
            last = last[0]
        try:
            return float(last)
        except ValueError:
            return None
