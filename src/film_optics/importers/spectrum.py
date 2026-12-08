import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class SpectrumData:
    name: str
    wavelength_nm: np.ndarray
    reflectance: np.ndarray
    aoi_deg: float | None = None
    source_format: str = "unknown"


def _read_text(path: Path) -> str:
    raw = path.read_bytes()

    for encoding in ("utf-8-sig", "cp1251", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue

    raise ValueError(f"Cannot decode spectrum file: {path}")


def _number(value: str) -> float:
    return float(value.replace(",", "."))


def _extract_aoi(header: list[str], filename: str) -> float | None:
    text = " ".join(header) + " " + filename
    match = re.search(r"AOI\s*=\s*([-+]?\d+(?:[.,]\d+)?)", text, re.IGNORECASE)

    if not match:
        return None

    return _number(match.group(1))


def _validate(
    wavelength_nm: np.ndarray,
    reflectance: np.ndarray,
    path: Path,
) -> tuple[np.ndarray, np.ndarray]:
    if len(wavelength_nm) == 0:
        raise ValueError(f"No spectral data found in {path}")

    if len(wavelength_nm) != len(reflectance):
        raise ValueError(f"Different wavelength and reflectance lengths: {path}")

    if not np.all(np.isfinite(wavelength_nm)):
        raise ValueError(f"Non-finite wavelength values: {path}")

    if not np.all(np.isfinite(reflectance)):
        raise ValueError(f"Non-finite reflectance values: {path}")

    if np.any(wavelength_nm <= 0):
        raise ValueError(f"Wavelengths must be positive: {path}")

    if np.any((reflectance < 0) | (reflectance > 1)):
        raise ValueError(f"Reflectance must be between 0 and 1: {path}")

    order = np.argsort(wavelength_nm)
    wavelength_nm = wavelength_nm[order]
    reflectance = reflectance[order]

    if np.any(np.diff(wavelength_nm) <= 0):
        raise ValueError(f"Wavelengths must be unique: {path}")

    return wavelength_nm, reflectance


def load_spectrum(filepath: str | Path) -> SpectrumData:
    path = Path(filepath)
    text = _read_text(path)
    lines = text.splitlines()

    # PerkinElmer UV WinLab: #DATA, wavelength in nm, reflectance in %.
    data_idx = next(
        (i for i, line in enumerate(lines) if line.strip() == "#DATA"),
        None,
    )

    if data_idx is not None:
        header = lines[:data_idx]
        wl, refl = [], []

        for line in lines[data_idx + 1:]:
            parts = line.replace(",", ".").split()

            if len(parts) < 2:
                continue

            try:
                wl.append(float(parts[0]))
                refl.append(float(parts[1]) / 100.0)
            except ValueError:
                continue

        wavelength_nm, reflectance = _validate(
            np.asarray(wl, dtype=float),
            np.asarray(refl, dtype=float),
            path,
        )

        return SpectrumData(
            name=path.stem,
            wavelength_nm=wavelength_nm,
            reflectance=reflectance,
            aoi_deg=_extract_aoi(header, path.name),
            source_format="PerkinElmer_UV_ASCII",
        )

    # FilmMgr and generic two-column spectra.
    # FilmMgr files can contain six columns:
    # wavenumber, R(%), T(%), absorption(%), phase R, phase T.
    header = []
    rows = []

    for line in lines:
        parts = line.replace(",", ".").split()

        if len(parts) < 2:
            continue

        try:
            values = [_number(value) for value in parts]
        except ValueError:
            header.append(line)
            continue

        rows.append(values)

    if not rows:
        raise ValueError(f"No numeric spectral rows found in {path}")

    data = np.asarray(rows, dtype=float)

    if data.ndim != 2 or data.shape[1] < 2:
        raise ValueError(f"Invalid spectral table: {path}")

    x_values = data[:, 0]
    reflectance = data[:, 1]

    # An explicit R(%) header takes priority over value-based detection.
    header_text = " ".join(header).lower()
    percent_header = (
        "r(%)" in header_text
        or "reflectance (%)" in header_text
        or "reflectance(%)" in header_text
    )

    if percent_header or np.max(reflectance) > 1.0:
        reflectance = reflectance / 100.0

    # FilmMgr text files store the horizontal axis in cm^-1.
    wavelength_nm = 1e7 / x_values

    wavelength_nm, reflectance = _validate(
        wavelength_nm,
        reflectance,
        path,
    )

    return SpectrumData(
        name=path.stem,
        wavelength_nm=wavelength_nm,
        reflectance=reflectance,
        aoi_deg=_extract_aoi(header, path.name),
        source_format="FilmMgr_Wavenumber" if data.shape[1] >= 6
        else "TwoColumn_Wavenumber",
    )
