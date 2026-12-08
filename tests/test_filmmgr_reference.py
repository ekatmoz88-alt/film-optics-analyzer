from __future__ import annotations

from pathlib import Path

import numpy as np

from film_optics.analysis.quality import QualityTarget
from film_optics.core.spectrum import compute_dan_spectrum
from film_optics.importers.dan import parse_dan
from film_optics.importers.yaml_materials import load_legacy_materials_yaml
from film_optics.materials.optical_material import OpticalMaterial
from film_optics.simulation.monte_carlo import run_monte_carlo

REPO_ROOT = Path(__file__).resolve().parents[1]
DAN_22_PATH = REPO_ROOT / "reference-data" / "metadata" / "22.dan"
REF_22_PATH = REPO_ROOT / "reference-data" / "expected-results" / "22.txt"
MATERIALS_PATH = REPO_ROOT / "data" / "materials" / "legacy-materials.yaml"


def _load_filmmgr_table(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    lines = path.read_bytes().decode("cp1251").splitlines()
    wavenumbers: list[float] = []
    r_pct: list[float] = []
    t_pct: list[float] = []
    a_pct: list[float] = []

    for line in lines[1:]:
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        wavenumbers.append(float(parts[0]))
        r_pct.append(float(parts[1]))
        t_pct.append(float(parts[2]))
        a_pct.append(float(parts[3]))

    return (
        np.array(wavenumbers, dtype=np.float64),
        np.array(r_pct, dtype=np.float64),
        np.array(t_pct, dtype=np.float64),
        np.array(a_pct, dtype=np.float64),
    )


def test_filmmgr_case_22_full_99_point_spectrum_regression():
    records = load_legacy_materials_yaml(MATERIALS_PATH)
    materials = {r.name: OpticalMaterial(r) for r in records}

    project = parse_dan(DAN_22_PATH, materials)
    assert project.warnings == ()
    assert project.lambdamkm == 0
    assert project.equivalent == 1
    assert len(project.layers) == 6

    spectrum = compute_dan_spectrum(project, materials)
    ref_nu, ref_r, ref_t, ref_a = _load_filmmgr_table(REF_22_PATH)

    assert len(ref_nu) == 99
    assert len(spectrum.wavelengths_um) == 99

    calc_nu = 10000.0 / spectrum.wavelengths_um[::-1]
    calc_r = spectrum.reflectance_pct[::-1]
    calc_t = spectrum.transmittance_pct[::-1]
    calc_a = 100.0 - calc_r - calc_t

    assert np.allclose(calc_nu, ref_nu, atol=0.5)
    assert np.allclose(calc_r, ref_r, atol=0.0015)
    assert np.allclose(calc_t, ref_t, atol=0.0015)
    assert np.allclose(calc_a, ref_a, atol=1e-9)


def test_filmmgr_case_22_monte_carlo_stability_bounds():
    records = load_legacy_materials_yaml(MATERIALS_PATH)
    materials = {r.name: OpticalMaterial(r) for r in records}
    project = parse_dan(DAN_22_PATH, materials)

    mc = run_monte_carlo(
        project,
        materials,
        sigma_um=0.005,
        attempts=25,
        target=QualityTarget.REFLECTION,
        goal_percent=50.0,
        seed=42,
    )

    assert mc.q_min <= mc.q_mean <= mc.q_max
    assert mc.q_std >= 0.0
    assert np.isfinite(mc.q_mean)
