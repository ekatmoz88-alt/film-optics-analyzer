from __future__ import annotations

import numpy as np
import pytest

from film_optics.analysis.quality import QualityTarget, evaluate_quality
from film_optics.analysis.sensitivity import compute_quality_derivatives
from film_optics.importers.dan import DanProject, parse_dan
from film_optics.importers.material_dat import MaterialRecord
from film_optics.materials.optical_material import OpticalMaterial
from film_optics.optimization.local import optimize_thicknesses
from film_optics.simulation.monte_carlo import run_monte_carlo


def _sample_project() -> tuple[DanProject, dict[str, OpticalMaterial]]:
    materials = {
        "Air": OpticalMaterial(MaterialRecord("Air", 1.0, 0.0, (), ())),
        "Glass": OpticalMaterial(MaterialRecord("Glass", 1.52, 0.0, (), ())),
    }
    dan_text = (
        "[Main]\nSpace=Air\nBlock=Glass\nLambdaMain=1.0\n"
        "LambdaB=0.8\nLambdaE=1.2\nSpectrPoints=11\nLambdamkm=1\n"
        "[Films]\nFilmsCount=3\nEquivalent=1\nOptical_Thickness=1\n"
        "N1=2.3\nH1=0.9\nN2=1.38\nH2=1.1\nN3=2.3\nH3=0.95\n"
        "[Modes]\n[Reper]\n[AngleParams]\n"
    )
    return parse_dan(dan_text, materials), materials


def test_quality_transmission_legacy_bug_switch() -> None:
    proj, mats = _sample_project()
    q_legacy = evaluate_quality(
        proj, mats, target=QualityTarget.TRANSMISSION, goal_percent=80.0, legacy_transmission_bug=True
    )
    q_fixed = evaluate_quality(
        proj, mats, target=QualityTarget.TRANSMISSION, goal_percent=80.0, legacy_transmission_bug=False
    )
    assert q_legacy == pytest.approx(80.0 * q_fixed, rel=1e-13)


def test_quality_derivatives_and_optimization() -> None:
    proj, mats = _sample_project()
    derivs = compute_quality_derivatives(proj, mats, target=QualityTarget.REFLECTION, goal_percent=90.0)
    assert len(derivs.first_derivatives) == 3
    assert len(derivs.second_derivatives) == 3
    assert derivs.local_nonoptimality >= 0.0
    assert derivs.stability_index >= 0.0

    opt = optimize_thicknesses(
        proj, mats, target=QualityTarget.REFLECTION, goal_percent=90.0, maxiter=50
    )
    assert opt.final_quality <= opt.initial_quality
    assert all(d >= 0.0 for d in opt.optimized_thicknesses_um)


def test_monte_carlo_stability_and_zero_clipping() -> None:
    proj, mats = _sample_project()
    mc_zero = run_monte_carlo(proj, mats, sigma_um=0.0, attempts=5, goal_percent=50.0, seed=1)
    assert mc_zero.q_mean == pytest.approx(mc_zero.q0, rel=1e-13)
    assert mc_zero.q_std == pytest.approx(0.0, abs=1e-15)

    mc_large = run_monte_carlo(proj, mats, sigma_um=5.0, attempts=20, goal_percent=50.0, seed=42)
    assert len(mc_large.q_samples) == 20
    assert np.all(np.isfinite(mc_large.q_samples))
    assert np.all(mc_large.r_min_pct <= mc_large.r_mean_pct + 1e-12)
    assert np.all(mc_large.r_mean_pct <= mc_large.r_max_pct + 1e-12)


def test_sensitivity_supports_zero_thickness():
    from dataclasses import replace
    proj, mats = _sample_project()
    proj = replace(proj, layers=(replace(proj.layers[0], thickness=0.0), *proj.layers[1:]))
    result = compute_quality_derivatives(proj, mats, delta_um=0.001)
    assert np.all(np.isfinite(result.first_derivatives))
    assert np.all(np.isfinite(result.second_derivatives))
