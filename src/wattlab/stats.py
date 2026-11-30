"""Small statistics helpers for repeated runs.

One run proves little: results wobble from run to run. So we repeat, then
report the middle (mean) and the wobble (standard deviation, and CV, which is
the wobble as a percentage of the mean).
"""

from __future__ import annotations

import statistics


def summarize(values: list[float]) -> dict[str, float | int]:
    """Mean, spread, and range of a list of numbers."""
    n = len(values)
    if n == 0:
        return {"n": 0}
    mean = statistics.fmean(values)
    stdev = statistics.stdev(values) if n >= 2 else 0.0
    return {
        "n": n,
        "mean": mean,
        "median": statistics.median(values),
        "stdev": stdev,
        "cv_percent": (100.0 * stdev / mean) if mean else 0.0,
        "min": min(values),
        "max": max(values),
    }
