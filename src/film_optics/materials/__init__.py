"""Optical material models and dispersion calculations."""

from film_optics.materials.dispersion import (
    interpolate_dispersion,
    linear_interpolate,
    natural_cubic_spline,
)
from film_optics.materials.optical_material import OpticalMaterial

__all__ = [
    "OpticalMaterial",
    "interpolate_dispersion",
    "linear_interpolate",
    "natural_cubic_spline",
]
