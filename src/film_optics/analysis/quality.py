from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import Enum

import numpy as np

from film_optics.core.spectrum import compute_dan_spectrum
from film_optics.core.transfer_matrix import Polarization
from film_optics.importers.dan import DanProject
from film_optics.materials.optical_material import OpticalMaterial


class QualityTarget(str, Enum):
    REFLECTION = "R"
    TRANSMISSION = "T"


def evaluate_quality(
    project: DanProject,
    materials: Mapping[str, OpticalMaterial] | None = None,
    *,
    target: QualityTarget = QualityTarget.REFLECTION,
    goal_percent: float = 50.0,
    thicknesses_override_um: Sequence[float] | None = None,
    dispersion_method: str = "linear",
    cos_theta_0: float = 1.0,
    polarization: Polarization = Polarization.TE,
    legacy_transmission_bug: bool = True,
    wavelengths_override_um: np.ndarray | None = None,
) -> float:
    """Return mean squared deviation from the requested R/T target."""
    if not np.isfinite(goal_percent):
        raise ValueError("goal_percent must be finite")

    spectrum = compute_dan_spectrum(
        project,
        materials,
        thicknesses_override_um=thicknesses_override_um,
        dispersion_method=dispersion_method,
        cos_theta_0=cos_theta_0,
        polarization=polarization,
        wavelengths_override_um=wavelengths_override_um,
    )

    if target == QualityTarget.REFLECTION:
        errors = goal_percent - spectrum.reflectance_pct
        squared_error = errors**2
    elif target == QualityTarget.TRANSMISSION:
        errors = goal_percent - spectrum.transmittance_pct
        weight = goal_percent if legacy_transmission_bug else 1.0
        squared_error = weight * errors**2
    else:
        raise ValueError(f"Unsupported quality target: {target!r}")

    return float(np.mean(squared_error))
