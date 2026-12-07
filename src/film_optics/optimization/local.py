from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from film_optics.analysis.quality import QualityTarget, evaluate_quality
from film_optics.core.transfer_matrix import Polarization
from film_optics.importers.dan import DanProject
from film_optics.materials.optical_material import OpticalMaterial


@dataclass(frozen=True)
class OptimizationResult:
    initial_quality: float
    final_quality: float
    initial_thicknesses_um: tuple[float, ...]
    optimized_thicknesses_um: tuple[float, ...]
    success: bool
    message: str
    iterations: int


def optimize_thicknesses(
    project: DanProject,
    materials: Mapping[str, OpticalMaterial] | None = None,
    *,
    target: QualityTarget = QualityTarget.REFLECTION,
    goal_percent: float = 50.0,
    initial_thicknesses_um: tuple[float, ...] | None = None,
    dispersion_method: str = "linear",
    cos_theta_0: float = 1.0,
    polarization: Polarization = Polarization.TE,
    legacy_transmission_bug: bool = True,
    maxiter: int = 500,
) -> OptimizationResult:
    """Optimize layer thicknesses using L-BFGS-B with nonnegative bounds."""
    if maxiter < 1:
        raise ValueError("maxiter must be positive")

    if initial_thicknesses_um is None:
        initial = np.asarray(
            [layer.thickness for layer in project.layers],
            dtype=float,
        )
    else:
        initial = np.asarray(initial_thicknesses_um, dtype=float)

    if initial.ndim != 1 or len(initial) != len(project.layers):
        raise ValueError("Initial thickness count must match project layers")

    if not np.all(np.isfinite(initial)) or np.any(initial < 0):
        raise ValueError("Initial thicknesses must be finite and nonnegative")

    def objective(thicknesses: np.ndarray) -> float:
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
        )

    initial_quality = objective(initial)

    if len(initial) == 0:
        return OptimizationResult(
            initial_quality, initial_quality, (), (), True,
            "Project has no layers to optimize", 0,
        )

    result = minimize(
        objective,
        initial,
        method="L-BFGS-B",
        bounds=[(0.0, None)] * len(initial),
        options={"maxiter": maxiter},
    )

    optimized = np.maximum(result.x, 0.0)

    return OptimizationResult(
        initial_quality=float(initial_quality),
        final_quality=float(objective(optimized)),
        initial_thicknesses_um=tuple(float(x) for x in initial),
        optimized_thicknesses_um=tuple(float(x) for x in optimized),
        success=bool(result.success),
        message=str(result.message),
        iterations=int(result.nit),
    )
