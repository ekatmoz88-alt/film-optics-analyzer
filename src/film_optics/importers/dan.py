from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from film_optics.materials.material_lookup import resolve_material_key
from film_optics.materials.optical_material import OpticalMaterial


class DanFormatError(ValueError):
    """Raised when a FilmMgr .dan file has invalid structure or parameters."""


@dataclass(frozen=True)
class DanLayer:
    """Single layer in a FilmMgr .dan project (in reversed / optical order)."""

    material: str | float
    raw_thickness: float
    thickness: float


@dataclass(frozen=True)
class DanProject:
    """Parsed FilmMgr .dan project."""

    space: str
    block: str
    lambda_main: float
    equivalent: int
    optical_thickness: bool
    layers: tuple[DanLayer, ...]
    lambda_begin: float
    lambda_end: float
    spectr_points: int
    sections: dict[str, dict[str, str]]
    lambdamkm: int = 1
    raw_lambda_begin: float | None = None
    raw_lambda_end: float | None = None
    warnings: tuple[str, ...] = ()


def _parse_sections(text: str) -> dict[str, dict[str, str]]:
    sections: dict[str, dict[str, str]] = {}
    current: str | None = None

    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue

        if line.startswith("[") and line.endswith("]"):
            current = line[1:-1].strip()
            if not current:
                raise DanFormatError(
                    f"Empty section name at line {line_number}"
                )
            if current in sections:
                raise DanFormatError(
                    f"Duplicate section [{current}]"
                )
            sections[current] = {}
            continue

        if current is None:
            raise DanFormatError(
                f"Parameter outside a section at line {line_number}"
            )

        if "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            raise DanFormatError(f"Empty key at line {line_number}")
        sections[current][key] = value

    return sections


def _get(
    sections: dict[str, dict[str, str]],
    key: str,
    *,
    required: bool = True,
    default: str = "",
) -> str:
    matches = [
        value
        for section in sections.values()
        for name, value in section.items()
        if name.casefold() == key.casefold()
    ]
    if not matches:
        if required:
            raise DanFormatError(f"Missing required parameter: {key}")
        return default
    if len(matches) > 1:
        raise DanFormatError(f"Parameter appears more than once: {key}")
    return matches[0]


def _get_in_section(
    section: Mapping[str, str],
    section_name: str,
    key: str,
    *,
    required: bool = True,
    default: str = "",
) -> str:
    matches = [
        value
        for name, value in section.items()
        if name.casefold() == key.casefold()
    ]
    if not matches:
        if required:
            raise DanFormatError(
                f"Missing required parameter '{key}' in [{section_name}]"
            )
        return default
    if len(matches) > 1:
        raise DanFormatError(
            f"Parameter '{key}' appears more than once in [{section_name}]"
        )
    return matches[0]


def _parse_float(value: str, key: str) -> float:
    cleaned = value.strip().replace(",", ".")
    try:
        parsed = float(cleaned)
    except ValueError as exc:
        raise DanFormatError(f"Invalid float value for '{key}': {value!r}") from exc
    if not np.isfinite(parsed):
        raise DanFormatError(f"Non-finite float value for '{key}': {value!r}")
    return parsed


def _parse_int(value: str, key: str) -> int:
    cleaned = value.strip()
    try:
        return int(cleaned)
    except ValueError as exc:
        raise DanFormatError(f"Invalid integer value for '{key}': {value!r}") from exc


def _resolve_n_at_wavelength(
    material_spec: str | float,
    materials: Mapping[str, OpticalMaterial] | None,
    wavelength_um: float,
) -> float:
    if isinstance(material_spec, float):
        if material_spec <= 0.0:
            raise DanFormatError(
                f"Refractive index must be positive, got {material_spec}"
            )
        return material_spec

    material_key = (
        resolve_material_key(material_spec, materials)
        if materials is not None
        else None
    )
    if material_key is None:
        raise DanFormatError(
            f"Material '{material_spec}' is required to compute optical thickness at {wavelength_um} um"
        )

    n_val, _ = materials[material_key].refractive_index(wavelength_um)
    if n_val <= 0.0 or not np.isfinite(n_val):
        raise DanFormatError(
            f"Invalid refractive index Re(n({wavelength_um}))={n_val} for material '{material_spec}'"
        )
    return float(n_val)


def parse_dan(
    source: str | Path,
    materials: Mapping[str, OpticalMaterial] | None = None,
) -> DanProject:
    """Parse a FilmMgr DAN file.

    A string argument is treated as file content.
    A Path argument is read using Windows-1251.
    """
    if isinstance(source, Path):
        text = source.read_bytes().decode("cp1251")
    else:
        text = source

    sections = _parse_sections(text)

    if "Main" not in sections:
        raise DanFormatError("Missing required section [Main]")
    if "Films" not in sections:
        raise DanFormatError("Missing required section [Films]")

    main_sec = sections["Main"]
    films_sec = sections["Films"]

    space = _get_in_section(main_sec, "Main", "Space")
    block = _get_in_section(main_sec, "Main", "Block")
    lambda_main = _parse_float(
        _get_in_section(main_sec, "Main", "LambdaMain"), "LambdaMain"
    )
    if lambda_main <= 0.0:
        raise DanFormatError(f"LambdaMain must be positive, got {lambda_main}")

    lambdamkm = _parse_int(_get(sections, "Lambdamkm"), "Lambdamkm")
    if lambdamkm not in (0, 1):
        raise DanFormatError(
            f"Unsupported Lambdamkm={lambdamkm}; expected 0 (cm-1) or 1 (micrometers)"
        )

    raw_lambda_begin = _parse_float(_get(sections, "LambdaB"), "LambdaB")
    raw_lambda_end = _parse_float(_get(sections, "LambdaE"), "LambdaE")
    spectr_points = _parse_int(_get(sections, "SpectrPoints"), "SpectrPoints")

    if raw_lambda_begin <= 0.0 or raw_lambda_end <= 0.0:
        raise DanFormatError(
            f"Invalid spectral range: LambdaB={raw_lambda_begin}, LambdaE={raw_lambda_end}"
        )

    if lambdamkm == 1:
        if raw_lambda_end < raw_lambda_begin:
            raise DanFormatError(
                f"Invalid spectral range: LambdaB={raw_lambda_begin}, LambdaE={raw_lambda_end}"
            )
        lambda_begin = raw_lambda_begin
        lambda_end = raw_lambda_end
    else:
        wavelength_1 = 10000.0 / raw_lambda_begin
        wavelength_2 = 10000.0 / raw_lambda_end
        lambda_begin = min(wavelength_1, wavelength_2)
        lambda_end = max(wavelength_1, wavelength_2)

    if spectr_points <= 0:
        raise DanFormatError(
            f"SpectrPoints must be positive, got {spectr_points}"
        )

    films_count = _parse_int(
        _get_in_section(films_sec, "Films", "FilmsCount"), "FilmsCount"
    )
    if films_count < 0:
        raise DanFormatError(
            f"FilmsCount must be non-negative, got {films_count}"
        )

    equivalent_raw = _get_in_section(
        films_sec, "Films", "Equivalent", required=False, default="0"
    )
    equivalent = _parse_int(equivalent_raw, "Equivalent") if equivalent_raw else 0

    opt_thick_flag = _parse_int(
        _get_in_section(films_sec, "Films", "Optical_Thickness"),
        "Optical_Thickness",
    )
    if opt_thick_flag not in (0, 1):
        raise DanFormatError(
            f"Optical_Thickness must be 0 or 1, got {opt_thick_flag}"
        )
    is_optical_thickness = opt_thick_flag == 1

    warnings: list[str] = []

    extra_entries = []
    for key in films_sec:
        match = re.fullmatch(r"(?:material|n|h)(\d+)", key, re.IGNORECASE)
        if match and int(match.group(1)) > films_count:
            extra_entries.append(key)

    if extra_entries:
        warnings.append(
            f"Section [Films] contains entries beyond FilmsCount={films_count}: "
            + ", ".join(sorted(extra_entries, key=str.casefold))
        )

    raw_layers: list[tuple[str | float, float]] = []

    for idx in range(1, films_count + 1):
        mat_val = _get_in_section(
            films_sec, "Films", f"Material{idx}", required=False, default=""
        )
        n_val = _get_in_section(
            films_sec, "Films", f"N{idx}", required=False, default=""
        )

        if not mat_val.strip() and not n_val.strip():
            warnings.append(
                f"Layer {idx} in [Films] is empty "
                f"(neither Material{idx} nor N{idx} is set)"
            )
            continue

        h_key = f"H{idx}"
        h_val = _parse_float(
            _get_in_section(films_sec, "Films", h_key), h_key
        )
        if h_val < 0.0:
            raise DanFormatError(
                f"Thickness {h_key} must be non-negative, got {h_val}"
            )

        if equivalent == 1 and n_val.strip():
            mat_spec: str | float = _parse_float(n_val, f"N{idx}")
        elif mat_val.strip():
            mat_spec = mat_val.strip()
        else:
            mat_spec = _parse_float(n_val, f"N{idx}")

        raw_layers.append((mat_spec, h_val))

    layers: list[DanLayer] = []
    for mat_spec, h_val in reversed(raw_layers):
        if is_optical_thickness:
            n_at_reference_wavelength = _resolve_n_at_wavelength(mat_spec, materials, lambda_main)
            phys_thickness = h_val / n_at_reference_wavelength
        else:
            phys_thickness = h_val

        phys_thickness *= lambda_main / 4.0

        layers.append(
            DanLayer(
                material=mat_spec,
                raw_thickness=h_val,
                thickness=phys_thickness,
            )
        )

    return DanProject(
        space=space,
        block=block,
        lambda_main=lambda_main,
        equivalent=equivalent,
        optical_thickness=is_optical_thickness,
        layers=tuple(layers),
        lambda_begin=lambda_begin,
        lambda_end=lambda_end,
        spectr_points=spectr_points,
        sections={sec: dict(vals) for sec, vals in sections.items()},
        lambdamkm=lambdamkm,
        raw_lambda_begin=raw_lambda_begin,
        raw_lambda_end=raw_lambda_end,
        warnings=tuple(warnings),
    )
