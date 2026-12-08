import pytest

from film_optics.core.spectrum import resolve_plus_ik
from film_optics.importers.material_dat import MaterialRecord
from film_optics.materials.material_lookup import resolve_material_key
from film_optics.materials.optical_material import OpticalMaterial


@pytest.fixture
def tellurium():
    record = MaterialRecord(
        name="Те",
        const_n=1.0,
        const_k=0.0,
        comments=(),
        table=(
            (1.0, 4.4, 0.7),
            (2.0, 4.2, 0.15),
            (5.0, 4.2, 0.002),
            (10.0, 4.1, 0.01),
        ),
    )
    return {"Те": OpticalMaterial(record)}


def test_latin_te_resolves_to_cyrillic_name(tellurium):
    assert resolve_material_key("Te", tellurium) == "Те"


def test_cyrillic_te_resolves_to_latin_name():
    record = MaterialRecord("Te", 1.0, 0.0, (), ())
    materials = {"Te": OpticalMaterial(record)}

    assert resolve_material_key("Те", materials) == "Te"


def test_exact_name_has_priority():
    records = {
        "Te": OpticalMaterial(MaterialRecord("Te", 1.5, 0.0, (), ())),
        "Те": OpticalMaterial(MaterialRecord("Те", 4.4, 0.7, (), ())),
    }

    assert resolve_material_key("Te", records) == "Te"
    assert resolve_material_key("Те", records) == "Те"


def test_te_spectral_values(tellurium):
    assert resolve_plus_ik("Te", 1.0, tellurium) == pytest.approx(4.4 + 0.7j)
    assert resolve_plus_ik("Те", 1.0, tellurium) == pytest.approx(4.4 + 0.7j)


def test_te_interpolation_at_six_micrometers(tellurium):
    result = resolve_plus_ik("Te", 6.0, tellurium)

    assert result == pytest.approx(4.18 + 0.0036j)
