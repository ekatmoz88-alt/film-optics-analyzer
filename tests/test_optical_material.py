import numpy as np
import pytest

from film_optics.importers.material_dat import MaterialRecord
from film_optics.materials import OpticalMaterial


@pytest.fixture
def tabulated_material():
    record = MaterialRecord(
        name="TestMaterial",
        const_n=1.5,
        const_k=0.01,
        comments=(),
        table=(
            (0.5, 1.6, 0.02),
            (1.0, 1.8, 0.04),
            (1.5, 2.0, 0.06),
        ),
    )
    return OpticalMaterial(record)


def test_linear_interpolation(tabulated_material):
    n, k = tabulated_material.refractive_index(0.75)

    assert n == pytest.approx(1.7)
    assert k == pytest.approx(0.03)


def test_complex_index(tabulated_material):
    result = tabulated_material.complex_index(1.0)

    assert result == pytest.approx(1.8 - 0.04j)


def test_constant_material():
    record = MaterialRecord(
        name="ConstantMaterial",
        const_n=1.5,
        const_k=0.02,
        comments=(),
        table=(),
    )
    material = OpticalMaterial(record)

    assert material.refractive_index(2.0) == (1.5, 0.02)


def test_reject_wavelength_outside_table(tabulated_material):
    with pytest.raises(ValueError):
        tabulated_material.refractive_index(2.0)


def test_reject_invalid_wavelength(tabulated_material):
    with pytest.raises(ValueError):
        tabulated_material.refractive_index(0.0)


def test_spectrum(tabulated_material):
    result = tabulated_material.spectrum(
        np.array([0.5, 1.0, 1.5])
    )

    assert result == pytest.approx(
        np.array([1.6 - 0.02j, 1.8 - 0.04j, 2.0 - 0.06j])
    )


def test_reject_unsorted_table():
    record = MaterialRecord(
        name="InvalidMaterial",
        const_n=1.5,
        const_k=0.01,
        comments=(),
        table=(
            (1.0, 1.8, 0.04),
            (0.5, 1.6, 0.02),
        ),
    )

    with pytest.raises(ValueError):
        OpticalMaterial(record)
