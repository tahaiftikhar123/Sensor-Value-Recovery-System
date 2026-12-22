"""Detect gaps, reconstruct readings, and assemble export tables."""

from dataclasses import dataclass
from itertools import combinations
from math import fsum

import numpy as np
import pandas as pd

from data_processing.validation import ValidatedData
from numerical_methods.lagrange_interpolation import lagrange_weights, local_indices
from numerical_methods.linear_interpolation import linear_weights
from numerical_methods.newton_interpolation import NEWTON_METHODS, NewtonCalculation, newton_calculation, newton_indices

DEFAULT_COMPARISON = ("Linear", "Lagrange")
METHODS = (*DEFAULT_COMPARISON, *NEWTON_METHODS)
RECORDED = "Recorded"
RECOVERED = "Recovered"
BOUNDARY = "Outside known time range"
INSUFFICIENT = "Insufficient known readings"
INVALID = "Numerically invalid estimate"


@dataclass
class Recovery:
    values: np.ndarray
    status: np.ndarray


@dataclass(frozen=True)
class Estimate:
    target: float
    method: str
    status: str
    value: float = np.nan
    anchors: tuple[int, ...] = ()
    weights: tuple[float, ...] = ()
    contributions: tuple[float, ...] = ()
    newton: NewtonCalculation | None = None

    @property
    def degree(self) -> int | None:
        return len(self.anchors) - 1 if self.status == RECOVERED else None


def estimate_at(
    times: np.ndarray, readings: np.ndarray, target: float, method: str, max_points: int = 4,
    *, known: np.ndarray | None = None, known_times: np.ndarray | None = None,
) -> Estimate:
    """Evaluate a target against sorted original observations and retain its calculation."""
    if method not in METHODS or max_points not in (2, 3, 4):
        raise ValueError("Select a supported interpolation method and two to four points.")
    if known is None:
        known = np.flatnonzero(np.isfinite(readings))
    if known_times is None:
        known_times = times[known]
    right = int(np.searchsorted(known_times, target))
    if right < len(known) and known_times[right] == target:
        index = int(known[right])
        return Estimate(target, method, RECORDED, float(readings[index]), (index,), (1.0,))
    if len(known) < 2:
        return Estimate(target, method, INSUFFICIENT)
    if right == 0 or right == len(known):
        return Estimate(target, method, BOUNDARY)
    if method == "Linear":
        selected = slice(right - 1, right + 1)
    elif method in NEWTON_METHODS:
        selected = newton_indices(known_times, target, right, max_points)
    else:
        selected = local_indices(known_times, target, right, max_points)
    anchors = tuple(map(int, known[selected]))
    positions = known_times[selected]
    try:
        if method in NEWTON_METHODS:
            calculation = newton_calculation(
                float(target), positions, readings[list(anchors)], backward=method == "Newton Backward",
            )
            value = calculation.value
            if np.isfinite(value):
                return Estimate(target, method, RECOVERED, value, anchors, newton=calculation)
            return Estimate(target, method, INVALID, anchors=anchors)
        weights = (
            linear_weights(float(target), *map(float, positions)) if method == "Linear"
            else lagrange_weights(float(target), positions)
        )
        terms = tuple(float(readings[index]) * weight for index, weight in zip(anchors, weights))
        value = sum(terms) if method == "Linear" else fsum(terms)
        if np.isfinite(value):
            return Estimate(target, method, RECOVERED, value, anchors, weights, terms)
    except (ArithmeticError, ValueError):
        pass
    return Estimate(target, method, INVALID, anchors=anchors)


def sensor_label(name: str) -> str:
    return name.replace("_", " ").strip().title()


def missing_summary(readings: pd.DataFrame) -> pd.DataFrame:
    missing = readings.isna().sum()
    return pd.DataFrame({
        "Sensor": [sensor_label(name) for name in readings],
        "Total": len(readings),
        "Available": (len(readings) - missing).to_numpy(),
        "Missing": missing.to_numpy(),
        "Missing %": (100 * missing / len(readings)).to_numpy(),
    })


def reconstruct(hours: np.ndarray, readings: np.ndarray, method: str) -> Recovery:
    if method not in METHODS:
        raise ValueError(f"Unknown interpolation method: {method}")
    if len(hours) != len(readings) or not np.isfinite(hours).all() or (np.diff(hours) <= 0).any():
        raise ValueError("Interpolation requires distinct, sorted elapsed hours for all readings.")

    values = np.asarray(readings, dtype=float).copy()
    known = np.isfinite(values)
    values[~known] = np.nan
    status = np.full(len(values), RECORDED, dtype=object)
    recorded = np.flatnonzero(known)
    known_times = hours[recorded]
    for index in np.flatnonzero(~known):
        estimate = estimate_at(hours, values, float(hours[index]), method, known=recorded, known_times=known_times)
        values[index] = estimate.value
        status[index] = estimate.status
    return Recovery(values, status)


def sensor_results(
    original: pd.DataFrame, data: ValidatedData, sensor: str, results: dict[str, Recovery]
) -> pd.DataFrame:
    indices = data.readings.index
    readings = data.readings[sensor]
    recorded = original.loc[indices, sensor].where(readings.notna(), "")
    table = pd.DataFrame({
        "Timestamp": original.loc[indices, data.time_column],
        "Original": recorded,
    })
    for method, result in results.items():
        completed = recorded.copy()
        recovered = result.status == RECOVERED
        completed.iloc[recovered] = result.values[recovered]
        table[method] = completed
        table[f"{method} status"] = result.status

    for first, second in combinations(results, 2):
        baseline, other = results[first], results[second]
        with np.errstate(over="ignore", invalid="ignore"):
            difference = other.values - baseline.values
        table[f"{second} − {first}"] = np.where(
            (baseline.status == RECOVERED) & (other.status == RECOVERED) & np.isfinite(difference),
            difference,
            np.nan,
        )
    return table.reindex(original.index)


def recover_all(
    original: pd.DataFrame, data: ValidatedData, method: str,
    results: dict[str, Recovery] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    completed = original.copy()
    summary = []
    for sensor in data.readings:
        readings = data.readings[sensor]
        result = results[sensor] if results is not None else reconstruct(data.hours, readings.to_numpy(), method)
        missing = readings.isna().to_numpy()
        recovered = result.status == RECOVERED
        completed.loc[readings.index[missing], sensor] = ""
        completed.loc[readings.index[recovered], sensor] = result.values[recovered]
        summary.append({
            "Sensor": sensor_label(sensor),
            "Missing Before": int(missing.sum()),
            "Recovered": int(recovered.sum()),
            "Remaining Missing": int((missing & ~recovered).sum()),
            "Numerically Invalid": int((result.status == INVALID).sum()),
        })
    return completed, pd.DataFrame(summary)
