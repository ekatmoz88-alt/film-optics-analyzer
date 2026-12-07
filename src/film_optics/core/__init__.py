"""Optical transfer-matrix and spectrum calculation engine."""

from film_optics.core.spectrum import (
    FilmTableRow,
    SpectrumData,
    build_films_table,
    compute_dan_spectrum,
    get_wavelength_grid,
    resolve_plus_ik,
)
from film_optics.core.transfer_matrix import (
    Polarization,
    effective_admittance,
    rt_energy,
    rt_energy_txo,
)

__all__ = [
    "FilmTableRow",
    "Polarization",
    "SpectrumData",
    "build_films_table",
    "compute_dan_spectrum",
    "effective_admittance",
    "get_wavelength_grid",
    "resolve_plus_ik",
    "rt_energy",
    "rt_energy_txo",
]
