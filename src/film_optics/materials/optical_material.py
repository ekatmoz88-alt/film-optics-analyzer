from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from film_optics.importers.material_dat import MaterialRecord


@dataclass(frozen=True)
class OpticalMaterial:
    """Optical properties of a material."""

    record: MaterialRecord

    def __post_init__(self) -> None:
        table = self.record.table
        if not table:
            if not np.isfinite(self.record.const_n):
                raise ValueError("ConstN must be finite")
            if not np.isfinite(self.record.const_k):
                raise ValueError("ConstK must be finite")
            return

        values = np.asarray(table, dtype=float)
        if values.ndim != 2 or values.shape[1] != 3:
            raise ValueError("Table must have shape (N, 3)")
        if not np.all(np.isfinite(values)):
            raise ValueError("Table values must be finite")
        if np.any(values[:, 0] <= 0):
            raise ValueError("Table wavelengths must be positive")
        if np.any(np.diff(values[:, 0]) <= 0):
            raise ValueError("Table wavelengths must be strictly increasing")

    def _validate_wavelengths(self, wavelengths: NDArray[np.float64]) -> None:
        if not np.all(np.isfinite(wavelengths)) or np.any(wavelengths <= 0):
            raise ValueError("Wavelength must be positive and finite")

        if self.record.table:
            wl_min = self.record.table[0][0]
            wl_max = self.record.table[-1][0]
            if np.any(wavelengths < wl_min) or np.any(wavelengths > wl_max):
                raise ValueError(
                    f"Wavelength out of table bounds [{wl_min}, {wl_max}]"
                )

    def refractive_index(self, wavelength: float) -> tuple[float, float]:
        wl = float(wavelength)
        self._validate_wavelengths(np.array([wl], dtype=np.float64))

        if not self.record.table:
            return float(self.record.const_n), float(self.record.const_k)

        values = np.asarray(self.record.table, dtype=np.float64)
        n = float(np.interp(wl, values[:, 0], values[:, 1]))
        k = float(np.interp(wl, values[:, 0], values[:, 2]))
        return n, k

    def complex_index(self, wavelength: float) -> complex:
        n, k = self.refractive_index(wavelength)
        return complex(n, -k)

    def spectrum(self, wavelengths: NDArray[np.float64]) -> NDArray[np.complex128]:
        wl_arr = np.asarray(wavelengths, dtype=np.float64)
        self._validate_wavelengths(wl_arr)

        if not self.record.table:
            n_arr = np.full(wl_arr.shape, self.record.const_n, dtype=np.float64)
            k_arr = np.full(wl_arr.shape, self.record.const_k, dtype=np.float64)
            return n_arr - 1j * k_arr

        values = np.asarray(self.record.table, dtype=np.float64)
        n_arr = np.interp(wl_arr, values[:, 0], values[:, 1])
        k_arr = np.interp(wl_arr, values[:, 0], values[:, 2])
        return n_arr - 1j * k_arr
