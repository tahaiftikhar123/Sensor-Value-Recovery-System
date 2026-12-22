"""Newton forward and backward finite-difference interpolation."""

from dataclasses import dataclass
from math import fsum, isfinite

import numpy as np

NEWTON_METHODS = ("Newton Forward", "Newton Backward")
SPACING_TOLERANCE = 1e-8


@dataclass(frozen=True)
class NewtonCalculation:
    step: float
    p: float
    differences: tuple[float, ...]
    factors: tuple[float, ...]

    @property
    def terms(self) -> tuple[float, ...]:
        return tuple(difference * factor for difference, factor in zip(self.differences, self.factors))

    @property
    def value(self) -> float:
        return fsum(self.terms)


def newton_indices(known: np.ndarray, target: float, right: int, max_points: int) -> np.ndarray:
    """Find a nearby evenly spaced stencil spanning the gap, preferring higher order."""
    if min(max_points, len(known)) == 2:
        return np.arange(right - 1, right + 1)
    known = np.asarray(known, dtype=float)
    before = known[max(0, right - max_points):right]
    after = known[right:right + max_points]
    starts = np.repeat(before, len(after))
    with np.errstate(over="ignore"):
        steps = np.tile(after, len(before)) - starts
    finite = np.isfinite(steps)
    steps, starts = steps[finite], starts[finite]
    for size in range(min(max_points, len(known)), 2, -1):
        offsets = np.arange(size) - np.arange(size - 1)[:, None]
        with np.errstate(over="ignore", invalid="ignore"):
            expected = starts[:, None, None] + steps[:, None, None] * offsets
            # Match each grid location to its nearest original recorded time.
            high = np.clip(np.searchsorted(known, expected), 1, len(known) - 1)
            low = high - 1
            indices = np.where(expected - known[low] <= known[high] - expected, low, high)
            spacing = np.diff(known[indices], axis=-1)
            equal = (np.abs(spacing / steps[:, None, None] - 1) <= SPACING_TOLERANCE).all(axis=-1)
        pair, window = np.nonzero(equal & np.isfinite(expected).all(axis=-1))
        if len(pair):
            candidates = indices[pair, window]
            with np.errstate(over="ignore"):
                distance = np.maximum(target - known[candidates[:, 0]], known[candidates[:, -1]] - target)
            best = np.lexsort((steps[pair], distance))[0]
            return candidates[best]
    return np.arange(right - 1, right + 1)


def newton_calculation(x: float, xs: np.ndarray, ys: np.ndarray, *, backward: bool = False) -> NewtonCalculation:
    if len(xs) < 2 or len(xs) != len(ys):
        raise ValueError("Newton interpolation needs at least two paired observations.")
    if not xs[0] <= x <= xs[-1]:
        raise ValueError("The target must be inside the known time range.")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        spacing = np.diff(np.asarray(xs, dtype=float))
        step = float(spacing[0])
        equally_spaced = isfinite(step) and step > 0 and np.all(np.abs(spacing / step - 1) <= SPACING_TOLERANCE)
    if not equally_spaced:
        raise ValueError("Newton finite differences require equally spaced observations.")

    base = -1 if backward else 0
    p = (x - float(xs[base])) / step
    row = tuple(map(float, ys))
    differences, factors = [row[base]], [1.0]
    for order in range(1, len(row)):
        row = tuple(right - left for left, right in zip(row, row[1:]))
        differences.append(row[base])
        shift = order - 1 if backward else 1 - order
        factors.append(factors[-1] * (p + shift) / order)
    return NewtonCalculation(step, p, tuple(differences), tuple(factors))
