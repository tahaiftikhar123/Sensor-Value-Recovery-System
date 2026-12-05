"""Interpolate between two original observations."""


def linear_weights(x: float, x0: float, x1: float) -> tuple[float, float]:
    if x1 <= x0:
        raise ValueError("Linear interpolation requires two distinct, ordered timestamps.")
    if not x0 <= x <= x1:
        raise ValueError("The target must be inside the known time range.")
    fraction = (x - x0) / (x1 - x0)
    return 1.0 - fraction, fraction


def linear_interpolate(x: float, x0: float, y0: float, x1: float, y1: float) -> float:
    left, right = linear_weights(x, x0, x1)
    # The convex form avoids overflow in y1 - y0 for extreme opposite readings.
    return left * y0 + right * y1
