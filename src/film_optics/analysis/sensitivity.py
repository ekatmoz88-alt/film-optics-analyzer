from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from film_optics.analysis.quality import QualityTarget, evaluate_quality
from film_optics.core.transfer_matrix import Polarization
from film_optics.importers.dan import DanProject
from film_optics.materials.optical_material import OpticalMaterial


@dataclass(frozen=True)
class QualityDerivativesResult:
    q0: float
    first_derivatives: NDArray[np.float64]
    second_derivatives: NDArray[np.float64]
    local_nonoptimality: float
    stability_index: float


def compute_quality_derivatives(
    project: DanProject,
    materials: Mapping[str, OpticalMaterial] | None = None,
    *,
    target: QualityTarget = QualityTarget.REFLECTION,
    goal_percent: float = 50.0,
    delta_um: float = 0.001,
    dispersion_method: str = "linear",
    cos_theta_0: float = 1.0,
    polarization: Polarization = Polarization.TE,
    legacy_transmission_bug: bool = True,
    wavelengths_override_um: NDArray[np.float64] | None = None,
) -> QualityDerivativesResult:
    if delta_um <= 0.0 or not np.isfinite(delta_um):
        raise ValueError("delta_um must be positive and finite")

    d0 = np.asarray([layer.thickness for layer in project.layers], dtype=np.float64)
    if not np.all(np.isfinite(d0)) or np.any(d0 < 0.0):
        raise ValueError("Layer thicknesses must be finite and non-negative")

    n_layers = len(d0)

    def quality(thicknesses: NDArray[np.float64]) -> float:
        return evaluate_quality(
            project,
            materials,
            target=target,
            goal_percent=goal_percent,
            thicknesses_override_um=thicknesses,
            dispersion_method=dispersion_method,
            cos_theta_0=cos_theta_0,
            polarization=polarization,
            legacy_transmission_bug=legacy_transmission_bug,
            wavelengths_override_um=wavelengths_override_um,
        )

    q0 = quality(d0)
    first = np.zeros(n_layers, dtype=np.float64)
    second = np.zeros(n_layers, dtype=np.float64)

    for i, thickness in enumerate(d0):
        step = delta_um
        plus = d0.copy()
        minus = d0.copy()
        plus[i] += step

        if thickness >= step:
            minus[i] -= step
            q_plus = quality(plus)
            q_minus = quality(minus)
            first[i] = (q_plus - q_minus) / (2.0 * step)
            second[i] = (q_plus - 2.0 * q0 + q_minus) / (step**2)
        else:
            plus2 = d0.copy()
            plus2[i] += 2.0 * step
            q_plus = quality(plus)
            q_plus2 = quality(plus2)
            first[i] = (-3.0 * q0 + 4.0 * q_plus - q_plus2) / (2.0 * step)
            second[i] = (q0 - 2.0 * q_plus + q_plus2) / (step**2)

    local_nonopt = float(np.mean(first**2)) if n_layers else 0.0
    stability = float(np.mean(second**2)) if n_layers else 0.0

    return QualityDerivativesResult(
        q0, first, second, local_nonopt, stability
    )
