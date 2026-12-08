from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from film_optics.core.transfer_matrix import Polarization, rt_energy
from film_optics.importers.dan import DanProject
from film_optics.materials.dispersion import interpolate_dispersion
from film_optics.materials.material_lookup import resolve_material_key
from film_optics.materials.optical_material import OpticalMaterial


@dataclass(frozen=True)
class FilmTableRow:
    """Row of Step2_FilmsTable (material, geom um, opt um, opt lambda/4)."""

    material_label: str
    geometric_thickness_um: float | None
    optical_thickness_um: float | None
    optical_thickness_qw: float | None


@dataclass(frozen=True)
class SpectrumData:
    """Computed R(%) and T(%) spectra across wavelength grid."""

    wavelengths_um: NDArray[np.float64]
    reflectance_pct: NDArray[np.float64]
    transmittance_pct: NDArray[np.float64]


def resolve_plus_ik(
    material_spec: str | complex,
    wavelength_um: float,
    materials: Mapping[str, OpticalMaterial] | None = None,
    *,
    dispersion_method: str = "linear",
) -> complex:
    """Evaluate complex refractive index in Mathematica's n + i*k convention."""
    if isinstance(material_spec, (int, float, complex)):
        return complex(material_spec)

    cleaned = material_spec.strip()
    try:
        return complex(float(cleaned.replace(",", ".")))
    except ValueError:
        pass

    material_key = (
        resolve_material_key(cleaned, materials)
        if materials is not None
        else None
    )
    if material_key is None:
        raise KeyError(f"Material '{material_spec}' not found in materials mapping")

    rec = materials[material_key].record
    if not rec.table:
        return complex(rec.const_n, rec.const_k)

    n_val, k_val = interpolate_dispersion(
        wavelength_um, rec.table, method=dispersion_method
    )
    return complex(n_val, k_val)


def get_wavelength_grid(project: DanProject) -> NDArray[np.float64]:
    """Build the wavelength grid using the units and order in the DAN file."""
    if project.lambdamkm == 0:
        # FilmMgr samples uniformly in wavenumber (cm-1), not in wavelength.
        nu_begin = project.raw_lambda_begin
        nu_end = project.raw_lambda_end
        if nu_begin is None or nu_end is None:
            raise ValueError(
                "Raw LambdaB/LambdaE values are required when Lambdamkm=0"
            )
        if project.spectr_points == 1:
            wavenumbers = np.array([nu_begin], dtype=np.float64)
        else:
            wavenumbers = np.linspace(
                nu_begin, nu_end, project.spectr_points, dtype=np.float64
            )
        return 10000.0 / wavenumbers

    if project.spectr_points == 1:
        return np.array([project.lambda_begin], dtype=np.float64)
    return np.linspace(
        project.lambda_begin,
        project.lambda_end,
        project.spectr_points,
        dtype=np.float64,
    )


def build_films_table(
    project: DanProject,
    materials: Mapping[str, OpticalMaterial] | None = None,
    *,
    dispersion_method: str = "linear",
) -> list[FilmTableRow]:
    """Build layer summary table matching Step2_FilmsTable."""
    rows: list[FilmTableRow] = [
        FilmTableRow(project.space, None, None, None)
    ]
    for layer in project.layers:
        label = (
            f"N = {layer.material}"
            if isinstance(layer.material, (int, float))
            else str(layer.material)
        )
        n_re = resolve_plus_ik(
            layer.material,
            project.lambda_main,
            materials,
            dispersion_method=dispersion_method,
        ).real
        ot_um = layer.thickness * n_re
        ot_qw = ot_um * 4.0 / project.lambda_main
        rows.append(
            FilmTableRow(
                material_label=label,
                geometric_thickness_um=layer.thickness,
                optical_thickness_um=ot_um,
                optical_thickness_qw=ot_qw,
            )
        )
    rows.append(FilmTableRow(project.block, None, None, None))
    return rows


def compute_dan_spectrum(
    project: DanProject,
    materials: Mapping[str, OpticalMaterial] | None = None,
    *,
    thicknesses_override_um: Sequence[float] | None = None,
    dispersion_method: str = "linear",
    cos_theta_0: float = 1.0,
    polarization: Polarization = Polarization.TE,
    wavelengths_override_um: NDArray[np.float64] | None = None,
) -> SpectrumData:
    """Exact equivalent of Step2_DanRT from solution.v01112.nb."""
    wavelengths = (
        wavelengths_override_um
        if wavelengths_override_um is not None
        else get_wavelength_grid(project)
    )
    dd = (
        list(thicknesses_override_um)
        if thicknesses_override_um is not None
        else [layer.thickness for layer in project.layers]
    )
    media_chain: list[str | float] = (
        [project.space]
        + [layer.material for layer in project.layers]
        + [project.block]
    )

    r_pct = np.empty(len(wavelengths), dtype=np.float64)
    t_pct = np.empty(len(wavelengths), dtype=np.float64)

    for idx, wl in enumerate(wavelengths):
        wl_float = float(wl)
        nnn = [
            resolve_plus_ik(
                mat, wl_float, materials, dispersion_method=dispersion_method
            )
            for mat in media_chain
        ]
        r_val, t_val = rt_energy(
            nnn=nnn,
            thicknesses_um=dd,
            wavelength_um=wl_float,
            cos_theta_0=cos_theta_0,
            polarization=polarization,
        )
        r_pct[idx] = 100.0 * r_val
        t_pct[idx] = 100.0 * t_val

    return SpectrumData(
        wavelengths_um=wavelengths,
        reflectance_pct=r_pct,
        transmittance_pct=t_pct,
    )
