"""Evaluate a local polynomial using the Lagrange basis."""

from math import fsum

import numpy as np


def local_indices(known_hours: np.ndarray, x: float, right: int, max_points: int = 4) -> np.ndarray:
    """Start with the bracketing pair and add the nearest remaining points."""
    start, stop = right - 1, right + 1
    while stop - start < min(max_points, len(known_hours)):
        if stop == len(known_hours) or (
            start > 0 and x - known_hours[start - 1] <= known_hours[stop] - x
        ):
            start -= 1
        else:
            stop += 1
    return np.arange(start, stop)


def lagrange_weights(x: float, xs: np.ndarray) -> tuple[float, ...]:
    if len(xs) < 2:
        raise ValueError("Lagrange interpolation needs at least two observations.")
    if len(set(xs)) != len(xs):
        raise ValueError("Lagrange interpolation requires distinct timestamps.")
    if not min(xs) <= x <= max(xs):
        raise ValueError("The target must be inside the known time range.")

    weights = []
    for i, xi in enumerate(xs):
        basis = 1.0
        for j, xj in enumerate(xs):
            if i != j:
                basis *= (x - float(xj)) / (float(xi) - float(xj))
        weights.append(basis)
    return tuple(weights)


def lagrange_interpolate(x: float, xs: np.ndarray, ys: np.ndarray) -> float:
    if len(xs) != len(ys):
        raise ValueError("Lagrange interpolation needs paired observations.")
    return fsum(float(y) * weight for y, weight in zip(ys, lagrange_weights(x, xs)))
