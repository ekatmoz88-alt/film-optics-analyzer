from __future__ import annotations

import numpy as np
import pytest

from film_optics.core.spectrum import (
    build_films_table,
    compute_dan_spectrum,
    get_wavelength_grid,
)
from film_optics.core.transfer_matrix import Polarization, rt_energy
from film_optics.importers.dan import parse_dan
from film_optics.importers.material_dat import MaterialRecord
from film_optics.materials.optical_material import OpticalMaterial


def test_mathematica_builtin_rt_examples() -> None:
    r1, t1 = rt_energy(
        nnn=[1.0, 1.0 + 0.01j, 1.0 + 100.0j, 1.0],
        thicknesses_um=[1000.0, 1.0],
        wavelength_um=1.0,
    )
    assert r1 == pytest.approx(0.000024999375015624656, rel=1e-12)
    assert t1 == pytest.approx(0.0, abs=1e-15)

    r2, t2 = rt_energy(
        nnn=[1.0, 1.0 + 100.0j, 1.0 + 0.01j, 1.0],
        thicknesses_um=[1.0, 1000.0],
        wavelength_um=1.0,
    )
    assert r2 == pytest.approx(0.9996001599360256, rel=1e-12)
    assert t2 == pytest.approx(0.0, abs=1e-15)


def test_zero_layers_single_interface_fresnel() -> None:
    r, t = rt_energy(nnn=[1.0, 1.5], thicknesses_um=[], wavelength_um=1.0)
    r_fresnel = ((1.0 - 1.5) / (1.0 + 1.5)) ** 2

    assert r == pytest.approx(r_fresnel, rel=1e-14)
    assert r + t == pytest.approx(1.0, rel=1e-14)


def test_back_light_reverses_stack_and_incident_medium() -> None:
    nnn = [1.0, 2.35 + 0.02j, 1.38, 1.52]
    dd = [0.12, 0.25]

    for pol in (Polarization.TE, Polarization.TM):
        r_back, t_back = rt_energy(
            nnn=nnn,
            thicknesses_um=dd,
            wavelength_um=1.0,
            cos_theta_0=0.9,
            polarization=pol,
            back_light=True,
        )
        r_rev, t_rev = rt_energy(
            nnn=list(reversed(nnn)),
            thicknesses_um=list(reversed(dd)),
            wavelength_um=1.0,
            cos_theta_0=0.9,
            polarization=pol,
        )

        assert r_back == pytest.approx(r_rev, rel=1e-14)
        assert t_back == pytest.approx(t_rev, rel=1e-14)


def test_rt_energy_validation_errors() -> None:
    with pytest.raises(ValueError, match="cos_theta_0"):
        rt_energy([1.0, 1.5], [], 1.0, cos_theta_0=0.0)

    with pytest.raises(ValueError, match="cos_theta_0"):
        rt_energy([1.0, 1.5], [], 1.0, cos_theta_0=1.2)

    with pytest.raises(ValueError, match="Wrong length"):
        rt_energy([1.0, 2.0, 1.5], [], 1.0)

    with pytest.raises(ValueError, match="non-negative"):
        rt_energy([1.0, 2.0, 1.5], [-0.1], 1.0)


def test_energy_conservation_lossless_stack() -> None:
    for pol in (Polarization.TE, Polarization.TM):
        for cos_t0 in (1.0, 0.8660254037844386):
            r, t = rt_energy(
                nnn=[1.0, 2.35, 1.38, 2.35, 1.52],
                thicknesses_um=[0.106, 0.181, 0.106],
                wavelength_um=1.0,
                cos_theta_0=cos_t0,
                polarization=pol,
            )
            assert r + t == pytest.approx(1.0, rel=1e-13)


def test_quarter_wave_high_reflector_peak() -> None:
    n0, nh, nl, ns = 1.0, 2.3, 1.38, 1.52
    d_h = 1.0 / (4.0 * nh)
    d_l = 1.0 / (4.0 * nl)

    r, t = rt_energy(
        nnn=[n0, nh, nl, nh, nl, nh, ns],
        thicknesses_um=[d_h, d_l, d_h, d_l, d_h],
        wavelength_um=1.0,
    )

    y_eff = ((nh / nl) ** 4) * (nh**2) / ns
    r_exact = ((n0 - y_eff) / (n0 + y_eff)) ** 2

    assert r == pytest.approx(r_exact, rel=1e-13)
    assert r + t == pytest.approx(1.0, rel=1e-13)


def test_dan_spectrum_and_films_table() -> None:
    materials = {
        "Air": OpticalMaterial(MaterialRecord("Air", 1.0, 0.0, (), ())),
        "Glass": OpticalMaterial(MaterialRecord("Glass", 1.52, 0.0, (), ())),
    }

    dan_text = (
        "[Main]\n"
        "Space=Air\n"
        "Block=Glass\n"
        "LambdaMain=1.0\n"
        "LambdaB=0.8\n"
        "LambdaE=1.2\n"
        "SpectrPoints=5\n"
        "Lambdamkm=1\n"
        "[Films]\n"
        "FilmsCount=2\n"
        "Equivalent=1\n"
        "Optical_Thickness=1\n"
        "N1=2.3\n"
        "H1=1.0\n"
        "N2=1.38\n"
        "H2=1.0\n"
        "[Modes]\n"
        "[Reper]\n"
        "[AngleParams]\n"
    )

    proj = parse_dan(dan_text, materials)
    assert np.allclose(
        get_wavelength_grid(proj), [0.8, 0.9, 1.0, 1.1, 1.2]
    )

    table = build_films_table(proj, materials)
    assert len(table) == 4
    assert table[1].material_label == "N = 1.38"
    assert table[1].optical_thickness_qw == pytest.approx(1.0)
    assert table[2].material_label == "N = 2.3"

    spec = compute_dan_spectrum(proj, materials)
    assert len(spec.wavelengths_um) == 5
    assert np.allclose(
        spec.reflectance_pct + spec.transmittance_pct, 100.0
    )


def test_wavenumber_grid_is_uniform_in_wavenumber():
    from film_optics.core.spectrum import get_wavelength_grid
    from film_optics.importers.dan import parse_dan

    dan_text = (
        "[Main]\n"
        "Space=Air\n"
        "Block=Glass\n"
        "LambdaMain=1.0\n"
        "LambdaB=8000\n"
        "LambdaE=25000\n"
        "SpectrPoints=5\n"
        "Lambdamkm=0\n"
        "[Films]\n"
        "FilmsCount=0\n"
        "Equivalent=0\n"
        "Optical_Thickness=0\n"
    )

    project = parse_dan(dan_text)
    grid = get_wavelength_grid(project)

    assert np.allclose(grid, 10000.0 / np.linspace(8000.0, 25000.0, 5))
    assert grid[0] == pytest.approx(1.25)
    assert grid[-1] == pytest.approx(0.4)
