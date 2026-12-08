import pytest

from film_optics.importers.dan import DanFormatError, parse_dan
from film_optics.importers.material_dat import MaterialRecord
from film_optics.materials import OpticalMaterial

SAMPLE_DAN = """[Main]
Space=1.0
Block=1.52
LambdaMain=3.0

[Films]
FilmsCount=2
Equivalent=1
Optical_Thickness=0
N1=2.0
H1=0.1
N2=1.5
H2=0.2

[Spectr]
Lambdamkm=1
LambdaB=2.0
LambdaE=5.0
SpectrPoints=301
"""


def test_parse_dan_physical_thickness_and_reverse():
    project = parse_dan(SAMPLE_DAN)

    assert project.space == "1.0"
    assert project.block == "1.52"
    assert project.lambda_main == pytest.approx(3.0)
    assert project.equivalent == 1
    assert project.optical_thickness is False
    assert project.lambda_begin == pytest.approx(2.0)
    assert project.lambda_end == pytest.approx(5.0)
    assert project.spectr_points == 301

    assert len(project.layers) == 2
    assert project.layers[0].material == pytest.approx(1.5)
    assert project.layers[0].raw_thickness == pytest.approx(0.2)
    assert project.layers[0].thickness == pytest.approx(0.2 * 3.0 / 4.0)

    assert project.layers[1].material == pytest.approx(2.0)
    assert project.layers[1].raw_thickness == pytest.approx(0.1)
    assert project.layers[1].thickness == pytest.approx(0.1 * 3.0 / 4.0)


def test_parse_dan_numeric_optical_thickness():
    text = SAMPLE_DAN.replace("Optical_Thickness=0", "Optical_Thickness=1")
    project = parse_dan(text)

    expected = 0.2 / 1.5 * 3.0 / 4.0
    assert project.layers[0].thickness == pytest.approx(expected)


def test_missing_main_section():
    text = SAMPLE_DAN.replace("[Main]", "[Settings]")
    with pytest.raises(DanFormatError):
        parse_dan(text)


def test_parse_wavenumber_units():
    text = SAMPLE_DAN.replace("Lambdamkm=1", "Lambdamkm=0")
    project = parse_dan(text)

    assert project.lambdamkm == 0
    assert project.raw_lambda_begin == pytest.approx(2.0)
    assert project.raw_lambda_end == pytest.approx(5.0)
    assert project.lambda_begin == pytest.approx(2000.0)
    assert project.lambda_end == pytest.approx(5000.0)


def test_named_material_optical_thickness():
    text = (
        SAMPLE_DAN.replace("Equivalent=1", "Equivalent=0")
        .replace("N1=2.0", "Material1=ZnSe").replace("N2=1.5", "Material2=As2S3")
        .replace("Optical_Thickness=0", "Optical_Thickness=1")
    )

    znse = OpticalMaterial(MaterialRecord("ZnSe", 2.4, 0.002, (), ()))
    as2s3 = OpticalMaterial(MaterialRecord("As2S3", 2.3, 0.002, (), ()))

    project = parse_dan(
        text,
        materials={"ZnSe": znse, "As2S3": as2s3},
    )

    assert len(project.layers) == 2

    assert project.layers[0].material == "As2S3"
    assert project.layers[0].raw_thickness == pytest.approx(0.2)
    assert project.layers[0].thickness == pytest.approx(0.2 / 2.3 * 3.0 / 4.0)

    assert project.layers[1].material == "ZnSe"
    assert project.layers[1].raw_thickness == pytest.approx(0.1)
    assert project.layers[1].thickness == pytest.approx(0.1 / 2.4 * 3.0 / 4.0)


def test_parse_dan_path_windows_1251(tmp_path):
    text = SAMPLE_DAN + "\n[Refer]\nNote=Тест кодировки Windows-1251\n"
    dan_path = tmp_path / "sample.dan"
    dan_path.write_bytes(text.encode("cp1251"))

    project = parse_dan(dan_path)

    assert project.sections["Refer"]["Note"] == "Тест кодировки Windows-1251"
    assert len(project.layers) == 2


def test_unsupported_lambdamkm_value():
    text = SAMPLE_DAN.replace("Lambdamkm=1", "Lambdamkm=2")

    with pytest.raises(DanFormatError, match="Unsupported Lambdamkm=2"):
        parse_dan(text)


def test_equivalent_one_prefers_numeric_n_over_material_name():
    text = (
        SAMPLE_DAN.replace("N1=2.0", "Material1=ZnSe\nN1=2.4")
        .replace("N2=1.5", "Material2=As2S3\nN2=2.3")
        .replace("Optical_Thickness=0", "Optical_Thickness=1")
    )

    project = parse_dan(text)

    assert project.layers[0].material == pytest.approx(2.3)
    assert project.layers[1].material == pytest.approx(2.4)


def test_extra_layer_entries_are_reported():
    text = SAMPLE_DAN.replace(
        "H2=0.2",
        "H2=0.2\nMaterial3=Extra\nH3=0.3",
    )
    project = parse_dan(text)

    assert len(project.layers) == 2
    assert len(project.warnings) == 1
    assert "beyond FilmsCount=2" in project.warnings[0]
    assert "Material3" in project.warnings[0]


def test_empty_layer_slot_is_reported():
    text = SAMPLE_DAN.replace(
        "N1=2.0\nH1=0.1",
        "H1=0.1",
    )
    project = parse_dan(text)

    assert len(project.layers) == 1
    assert any(
        "Layer 1" in warning and "is empty" in warning
        for warning in project.warnings
    )
