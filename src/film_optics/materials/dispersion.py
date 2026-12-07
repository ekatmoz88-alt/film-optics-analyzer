from __future__ import annotations

from collections.abc import Sequence
import math

Point2D = tuple[float, float]
DispersionRow = tuple[float, float, float]


def _validated_points(points: Sequence[Point2D]) -> tuple[Point2D, ...]:
    if len(points) < 2:
        raise ValueError("At least two points are required")

    result = tuple((float(x), float(y)) for x, y in points)
    if not all(math.isfinite(x) and math.isfinite(y) for x, y in result):
        raise ValueError("Point coordinates must be finite")

    if any(result[i][0] >= result[i + 1][0] for i in range(len(result) - 1)):
        raise ValueError("X coordinates must be strictly increasing")

    return result


def linear_interpolate(x: float, points: Sequence[Point2D]) -> float:
    """Piecewise-linear interpolation with linear extrapolation at both ends."""
    values = _validated_points(points)
    x = float(x)
    if not math.isfinite(x):
        raise ValueError("Interpolation coordinate must be finite")

    if x <= values[0][0]:
        left, right = values[0], values[1]
    elif x >= values[-1][0]:
        left, right = values[-2], values[-1]
    else:
        for index in range(len(values) - 1):
            if values[index][0] <= x <= values[index + 1][0]:
                left, right = values[index], values[index + 1]
                break

    x0, y0 = left
    x1, y1 = right
    return y0 + (x - x0) * (y1 - y0) / (x1 - x0)


def natural_cubic_spline(x: float, points: Sequence[Point2D]) -> float:
    """Evaluate a natural cubic spline; endpoint segments are extrapolated."""
    values = _validated_points(points)
    x = float(x)
    if not math.isfinite(x):
        raise ValueError("Interpolation coordinate must be finite")

    count = len(values)
    second = [0.0] * count
    work = [0.0] * count

    # Natural boundary conditions: second derivatives are zero at both ends.
    for i in range(1, count - 1):
        x_prev, y_prev = values[i - 1]
        x_curr, y_curr = values[i]
        x_next, y_next = values[i + 1]
        span = x_next - x_prev
        sigma = (x_curr - x_prev) / span
        pivot = sigma * second[i - 1] + 2.0
        second[i] = (sigma - 1.0) / pivot
        slope_change = (
            (y_next - y_curr) / (x_next - x_curr)
            - (y_curr - y_prev) / (x_curr - x_prev)
        )
        work[i] = (6.0 * slope_change / span - sigma * work[i - 1]) / pivot

    for i in range(count - 2, -1, -1):
        second[i] = second[i] * second[i + 1] + work[i]

    if x <= values[0][0]:
        low = 0
    elif x >= values[-1][0]:
        low = count - 2
    else:
        low = next(
            i for i in range(count - 1)
            if values[i][0] <= x <= values[i + 1][0]
        )

    x0, y0 = values[low]
    x1, y1 = values[low + 1]
    width = x1 - x0
    a = (x1 - x) / width
    b = (x - x0) / width

    return (
        a * y0
        + b * y1
        + ((a**3 - a) * second[low] + (b**3 - b) * second[low + 1])
        * width**2 / 6.0
    )


def interpolate_dispersion(
    wavelength_um: float,
    points: Sequence[DispersionRow],
    *,
    method: str = "linear",
) -> tuple[float, float]:
    """Return (n, k) from rows encoded as (wavelength_um, n, k)."""
    if method not in {"linear", "spline"}:
        raise ValueError("method must be 'linear' or 'spline'")
    if len(points) < 2:
        raise ValueError("At least two dispersion points are required")

    n_points = tuple((row[0], row[1]) for row in points)
    k_points = tuple((row[0], row[2]) for row in points)
    evaluator = linear_interpolate if method == "linear" else natural_cubic_spline
    return (
        evaluator(wavelength_um, n_points),
        evaluator(wavelength_um, k_points),
    )
