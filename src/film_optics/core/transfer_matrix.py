from __future__ import annotations

from collections.abc import Sequence
from enum import Enum

import numpy as np


class Polarization(str, Enum):
    TE = "TE"  # x = 0 in pTx
    TM = "TM"  # x = 1 in pTx


def effective_admittance(
    n_complex: complex,
    cos_theta_0: float,
    polarization: Polarization,
    n0: complex = 1.0 + 0.0j,
) -> complex:
    x = 0 if polarization == Polarization.TE else 1
    sin2_term = (n0**2) * (1.0 - cos_theta_0**2)
    root = np.sqrt((n_complex**2) - sin2_term + 0j)
    return complex(root / (n_complex ** (2 * x)))


def rt_energy_txo(
    p_ti: Sequence[complex],
    phase_thicknesses: Sequence[complex],
) -> tuple[float, float]:
    if len(p_ti) < 2:
        raise ValueError(f"p_ti must contain at least 2 media, got {len(p_ti)}")
    length = len(p_ti) - 2
    if len(phase_thicknesses) != length:
        raise ValueError("phase_thicknesses length must match layer count")

    old_p0 = p0 = complex(p_ti[0])
    old_pl = pl = complex(p_ti[length + 1])

    if length > 0:
        mat = np.eye(2, dtype=np.complex128)
        for i in range(length):
            pi = complex(p_ti[i + 1])
            angi = complex(phase_thicknesses[i])
            cos_a = np.cos(angi)
            sin_a = np.sin(angi)
            layer_mat = np.array(
                [[cos_a, (-1j / pi) * sin_a], [-1j * pi * sin_a, cos_a]],
                dtype=np.complex128,
            )
            mat = mat @ layer_mat
        p0 = (mat[0, 0] + mat[0, 1] * pl) * p0
        pl = mat[1, 0] + mat[1, 1] * pl

    denom = p0 + pl
    reflectance = float(np.abs((p0 - pl) / denom) ** 2)
    transmittance = float((old_pl.real / old_p0.real) * (np.abs((2.0 * old_p0) / denom) ** 2))
    return reflectance, transmittance


def rt_energy(
    nnn: Sequence[complex],
    thicknesses_um: Sequence[float],
    wavelength_um: float,
    *,
    cos_theta_0: float = 1.0,
    polarization: Polarization = Polarization.TE,
    back_light: bool = False,
) -> tuple[float, float]:
    if wavelength_um <= 0.0 or not np.isfinite(wavelength_um):
        raise ValueError(f"Wavelength must be positive and finite, got {wavelength_um}")
    if not np.isfinite(cos_theta_0) or cos_theta_0 <= 0.0 or cos_theta_0 > 1.0:
        raise ValueError(f"cos_theta_0 must be in (0, 1], got {cos_theta_0}")
    if len(nnn) < 2:
        raise ValueError(f"nnn must include at least 2 media, got {len(nnn)}")
    if len(thicknesses_um) != len(nnn) - 2:
        raise ValueError(f"Wrong length: got {len(thicknesses_um)} layers for {len(nnn)} media")

    nnn_arr = np.asarray(nnn, dtype=np.complex128)
    dd_arr = np.asarray(thicknesses_um, dtype=np.float64)

    if not np.all(np.isfinite(nnn_arr)):
        raise ValueError("Refractive indices must be finite")
    if not np.all(np.isfinite(dd_arr)) or np.any(dd_arr < 0.0):
        raise ValueError("Layer thicknesses must be finite and non-negative")

    if back_light:
        nnn_arr = nnn_arr[::-1]
        dd_arr = dd_arr[::-1]

    n0 = complex(nnn_arr[0])
    nn_layers = nnn_arr[1:-1]

    if len(dd_arr) == 0:
        phase: Sequence[complex] = ()
    else:
        sin2_term = (n0**2) * (1.0 - cos_theta_0**2)
        phase = (2.0 * np.pi * dd_arr / wavelength_um) * np.sqrt((nn_layers**2) - sin2_term + 0j)

    p_ti = [effective_admittance(complex(n), cos_theta_0, polarization, n0) for n in nnn_arr]
    return rt_energy_txo(p_ti, phase)
