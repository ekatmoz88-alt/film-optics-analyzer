import pytest

from film_optics.materials.dispersion import (
    interpolate_dispersion,
    linear_interpolate,
    natural_cubic_spline,
)


def test_linear_interpolation_between_points():
    assert linear_interpolate(0.75, ((0.5, 1.6), (1.0, 1.8))) == pytest.approx(1.7)


def test_linear_extrapolation_at_both_ends():
    points = ((1.0, 2.0), (2.0, 4.0))
    assert linear_interpolate(0.0, points) == pytest.approx(0.0)
    assert linear_interpolate(3.0, points) == pytest.approx(6.0)


def test_natural_spline_has_zero_second_derivative_at_boundaries():
    points = ((0.0, 0.0), (1.0, 1.0), (2.0, 0.0))
    assert natural_cubic_spline(0.5, points) == pytest.approx(0.6875)
    assert natural_cubic_spline(1.5, points) == pytest.approx(0.6875)


def test_natural_spline_extrapolates_using_endpoint_segments():
    points = ((0.0, 0.0), (1.0, 1.0), (2.0, 0.0))
    assert natural_cubic_spline(-1.0, points) == pytest.approx(-1.0)
    assert natural_cubic_spline(3.0, points) == pytest.approx(-1.0)


def test_two_point_spline_is_linear():
    points = ((0.0, 1.0), (2.0, 5.0))
    assert natural_cubic_spline(1.0, points) == pytest.approx(3.0)


def test_dispersion_returns_n_and_k():
    rows = ((0.5, 1.6, 0.02), (1.0, 1.8, 0.04))
    assert interpolate_dispersion(0.75, rows) == pytest.approx((1.7, 0.03))


def test_dispersion_can_select_spline():
    rows = ((0.0, 0.0, 0.0), (1.0, 1.0, 2.0), (2.0, 0.0, 0.0))
    assert interpolate_dispersion(0.5, rows, method="spline") == pytest.approx(
        (0.6875, 1.375)
    )


@pytest.mark.parametrize(
    "points",
    [(), ((1.0, 2.0),), ((0.0, 1.0), (0.0, 2.0)), ((1.0, 2.0), (0.0, 3.0))],
)
def test_rejects_insufficient_or_unsorted_points(points):
    with pytest.raises(ValueError):
        linear_interpolate(0.5, points)


def test_rejects_unknown_dispersion_method():
    with pytest.raises(ValueError):
        interpolate_dispersion(1.0, ((0.5, 1.0, 0.0), (1.5, 2.0, 0.0)), method="cubic")
