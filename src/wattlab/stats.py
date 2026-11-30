"""Small statistics helpers for repeated runs.

One run proves little: results wobble from run to run. So we repeat, then
report the middle (mean) and the wobble (standard deviation, and CV, which is
the wobble as a percentage of the mean).
"""

from __future__ import annotations

import statistics


def correlation(xs: list[float], ys: list[float]) -> float:
    """Pearson correlation: +1 when two series rise and fall together, 0 when unrelated."""
    n = len(xs)
    if n < 2 or n != len(ys):
        return 0.0
    mean_x, mean_y = statistics.fmean(xs), statistics.fmean(ys)
    cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    var_x = sum((x - mean_x) ** 2 for x in xs)
    var_y = sum((y - mean_y) ** 2 for y in ys)
    if var_x == 0 or var_y == 0:
        return 0.0
    return cov / (var_x * var_y) ** 0.5


def linear_fit(xs: list[float], ys: list[float]) -> dict[str, float] | None:
    """Best straight line y = intercept + slope * x (least squares), with its R-squared.

    Returns None when there are too few points or x never changes.
    """
    n = len(xs)
    if n < 2 or n != len(ys):
        return None
    mean_x, mean_y = statistics.fmean(xs), statistics.fmean(ys)
    var_x = sum((x - mean_x) ** 2 for x in xs)
    if var_x == 0:
        return None
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / var_x
    intercept = mean_y - slope * mean_x
    total = sum((y - mean_y) ** 2 for y in ys)
    residual = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    r_squared = 1.0 - residual / total if total > 0 else 1.0
    return {"slope": slope, "intercept": intercept, "r_squared": r_squared, "n": n}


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
