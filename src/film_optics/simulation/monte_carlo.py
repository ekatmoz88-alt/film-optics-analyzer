from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from film_optics.analysis.quality import QualityTarget, evaluate_quality
from film_optics.core.spectrum import compute_dan_spectrum
from film_optics.core.transfer_matrix import Polarization
from film_optics.importers.dan import DanProject
from film_optics.materials.optical_material import OpticalMaterial


@dataclass(frozen=True)
class MonteCarloResult:
    """Statistical stability result matching Step3_Damage from solution.v01112.nb."""

    q0: float
    q_mean: float
    q_std: float
    q_min: float
    q_max: float
    q_samples: NDArray[np.float64]
    wavelengths_um: NDArray[np.float64]
    r_mean_pct: NDArray[np.float64]
    r_min_pct: NDArray[np.float64]
    r_max_pct: NDArray[np.float64]
    t_mean_pct: NDArray[np.float64]
    t_min_pct: NDArray[np.float64]
    t_max_pct: NDArray[np.float64]


def run_monte_carlo(
    project: DanProject,
    materials: Mapping[str, OpticalMaterial] | None = None,
    *,
    sigma_um: float,
    attempts: int = 100,
    target: QualityTarget = QualityTarget.REFLECTION,
    goal_percent: float = 50.0,
    dispersion_method: str = "linear",
    cos_theta_0: float = 1.0,
    polarization: Polarization = Polarization.TE,
    legacy_transmission_bug: bool = True,
    wavelengths_override_um: NDArray[np.float64] | None = None,
    seed: int | None = None,
) -> MonteCarloResult:
    """Run Monte Carlo thickness perturbation simulation (Step3_Damage)."""
    if sigma_um < 0.0 or not np.isfinite(sigma_um):
        raise ValueError("sigma_um must be non-negative and finite")
    if attempts < 1:
        raise ValueError("attempts must be at least 1")

    rng = np.random.default_rng(seed)
    d0 = np.asarray([layer.thickness for layer in project.layers], dtype=np.float64)
    n_layers = len(d0)

    q0 = evaluate_quality(
        project,
        materials,
        target=target,
        goal_percent=goal_percent,
        thicknesses_override_um=d0,
        dispersion_method=dispersion_method,
        cos_theta_0=cos_theta_0,
        polarization=polarization,
        legacy_transmission_bug=legacy_transmission_bug,
        wavelengths_override_um=wavelengths_override_um,
    )

    q_samples = np.empty(attempts, dtype=np.float64)
    r_runs: list[NDArray[np.float64]] = []
    t_runs: list[NDArray[np.float64]] = []
    wavelengths: NDArray[np.float64] | None = None

    for idx in range(attempts):
        raw_noise = sigma_um * rng.standard_normal(n_layers)
        d_perturbed = d0 + np.maximum(-d0, raw_noise)
        spec = compute_dan_spectrum(
            project,
            materials,
            thicknesses_override_um=d_perturbed,
            dispersion_method=dispersion_method,
            cos_theta_0=cos_theta_0,
            polarization=polarization,
            wavelengths_override_um=wavelengths_override_um,
        )
        if wavelengths is None:
            wavelengths = spec.wavelengths_um
        r_runs.append(spec.reflectance_pct)
        t_runs.append(spec.transmittance_pct)

        if target == QualityTarget.REFLECTION:
            sq_err = (goal_percent - spec.reflectance_pct) ** 2
        else:
            weight = goal_percent if legacy_transmission_bug else 1.0
            sq_err = weight * ((goal_percent - spec.transmittance_pct) ** 2)
        q_samples[idx] = float(np.mean(sq_err))

    r_mat = np.vstack(r_runs)
    t_mat = np.vstack(t_runs)

    return MonteCarloResult(
        q0=q0,
        q_mean=float(np.mean(q_samples)),
        q_std=float(np.std(q_samples)),
        q_min=float(np.min(q_samples)),
        q_max=float(np.max(q_samples)),
        q_samples=q_samples,
        wavelengths_um=wavelengths if wavelengths is not None else np.array([], dtype=np.float64),
        r_mean_pct=np.mean(r_mat, axis=0),
        r_min_pct=np.min(r_mat, axis=0),
        r_max_pct=np.max(r_mat, axis=0),
        t_mean_pct=np.mean(t_mat, axis=0),
        t_min_pct=np.min(t_mat, axis=0),
        t_max_pct=np.max(t_mat, axis=0),
    )
