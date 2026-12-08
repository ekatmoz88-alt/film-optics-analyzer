from __future__ import annotations

import pytest

from film_optics.importers.refractiveindex import (
    evaluate_dispersion_formula,
    parse_refractiveindex_yaml,
)
from film_optics.materials.optical_material import OpticalMaterial


def test_sellmeier_formula_1_fused_silica():
    coeffs = (0.0, 0.6961663, 0.0684043, 0.4079426, 0.1162414, 0.8974794, 9.896161)
    n_5876 = evaluate_dispersion_formula(1, coeffs, 0.58756)
    assert n_5876 == pytest.approx(1.45846, abs=1e-4)


def test_cauchy_formula_5():
    n_val = evaluate_dispersion_formula(5, (1.5, 0.01, -2.0), 0.5)
    assert n_val == pytest.approx(1.5 + 0.01 / 0.25)


def test_parse_refractiveindex_formula_and_tabulated_k(tmp_path):
    yml = tmp_path / "SiO2_test.yml"
    yml.write_text(
        """REFERENCES: "Malitson 1965"
DATA:
  - type: formula 1
    wavelength_range: 0.21 3.71
    coefficients: 0 0.6961663 0.0684043 0.4079426 0.1162414 0.8974794 9.896161
  - type: tabulated k
    data: |
      0.21 0.001
      1.00 0.000
      3.71 0.002
""",
        encoding="utf-8",
    )

    rec = parse_refractiveindex_yaml(yml)
    mat = OpticalMaterial(rec)
    n_val, k_val = mat.refractive_index(0.58756)

    assert len(rec.table) == 401
    assert n_val == pytest.approx(1.45846, abs=2e-4)
    assert k_val > 0.0
