from __future__ import annotations

import math
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import yaml

from film_optics.importers.material_dat import (
    MaterialDataEntry,
    MaterialRecord,
)


class RefractiveIndexFormatError(ValueError):
    """Invalid RefractiveIndex.INFO YAML material."""


def _numbers(value: object) -> tuple[float, ...]:
    if isinstance(value, (list, tuple)):
        return tuple(float(x) for x in value)

    return tuple(
        float(x)
        for x in re.findall(
            r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?",
            str(value),
        )
    )


def _table(value: object) -> tuple[tuple[float, ...], ...]:
    rows = []

    for line in str(value).splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue

        values = _numbers(line)
        if values:
            rows.append(values)

    if not rows:
        raise RefractiveIndexFormatError("Empty tabulated data")

    width = len(rows[0])
    if width not in (2, 3) or any(len(row) != width for row in rows):
        raise RefractiveIndexFormatError("Invalid tabulated data columns")

    if any(row[0] <= 0 for row in rows):
        raise RefractiveIndexFormatError("Wavelengths must be positive")

    if any(rows[i][0] >= rows[i + 1][0] for i in range(len(rows) - 1)):
        raise RefractiveIndexFormatError(
            "Wavelengths must be strictly increasing"
        )

    return tuple(rows)


def _range(value: object) -> tuple[float, float] | None:
    if value is None:
        return None

    values = _numbers(value)
    if len(values) != 2:
        raise RefractiveIndexFormatError(
            "wavelength_range must contain two values"
        )

    low, high = values
    if low <= 0 or high <= low:
        raise RefractiveIndexFormatError("Invalid wavelength range")

    return low, high


def evaluate_dispersion_formula(
    formula: int,
    coefficients: Sequence[float],
    wavelength_um: float,
) -> float:
    """Evaluate refractive index n(lambda) for RefractiveIndex.INFO formulas 1..9."""
    wl = float(wavelength_um)
    if wl <= 0.0 or not math.isfinite(wl):
        raise RefractiveIndexFormatError(f"Invalid wavelength: {wavelength_um}")

    c = list(coefficients)
    if not c:
        raise RefractiveIndexFormatError("Formula has no coefficients")

    wl2 = wl * wl

    if formula == 1:
        n2 = 1.0 + c[0]
        for idx in range(1, len(c) - 1, 2):
            denom = wl2 - c[idx + 1] ** 2
            if denom == 0.0:
                raise RefractiveIndexFormatError("Pole encountered in formula 1")
            n2 += (c[idx] * wl2) / denom
        return math.sqrt(max(n2, 0.0))

    if formula == 2:
        n2 = 1.0 + c[0]
        for idx in range(1, len(c) - 1, 2):
            denom = wl2 - c[idx + 1]
            if denom == 0.0:
                raise RefractiveIndexFormatError("Pole encountered in formula 2")
            n2 += (c[idx] * wl2) / denom
        return math.sqrt(max(n2, 0.0))

    if formula == 3:
        n2 = c[0]
        for idx in range(1, len(c) - 1, 2):
            n2 += c[idx] * (wl ** c[idx + 1])
        return math.sqrt(max(n2, 0.0))

    if formula == 4:
        if len(c) < 9:
            raise RefractiveIndexFormatError("Formula 4 requires at least 9 coefficients")
        denom1 = wl2 - (c[3] ** c[4])
        denom2 = wl2 - (c[7] ** c[8])
        if denom1 == 0.0 or denom2 == 0.0:
            raise RefractiveIndexFormatError("Pole encountered in formula 4")
        n2 = (
            c[0]
            + (c[1] * (wl ** c[2])) / denom1
            + (c[5] * (wl ** c[6])) / denom2
        )
        for idx in range(9, len(c) - 1, 2):
            n2 += c[idx] * (wl ** c[idx + 1])
        return math.sqrt(max(n2, 0.0))

    if formula == 5:
        n_val = c[0]
        for idx in range(1, len(c) - 1, 2):
            n_val += c[idx] * (wl ** c[idx + 1])
        return float(n_val)

    if formula == 6:
        inv_wl2 = 1.0 / wl2
        n_minus_1 = c[0]
        for idx in range(1, len(c) - 1, 2):
            denom = c[idx + 1] - inv_wl2
            if denom == 0.0:
                raise RefractiveIndexFormatError("Pole encountered in formula 6")
            n_minus_1 += c[idx] / denom
        return 1.0 + n_minus_1

    if formula == 7:
        if len(c) < 6:
            raise RefractiveIndexFormatError("Formula 7 requires 6 coefficients")
        denom = wl2 - 0.028
        if denom == 0.0:
            raise RefractiveIndexFormatError("Pole encountered in formula 7")
        return (
            c[0]
            + c[1] / denom
            + c[2] / (denom * denom)
            + c[3] * wl2
            + c[4] * (wl2 * wl2)
            + c[5] * (wl2 * wl2 * wl2)
        )

    if formula == 8:
        if len(c) < 4:
            raise RefractiveIndexFormatError("Formula 8 requires 4 coefficients")
        denom = wl2 - c[2]
        if denom == 0.0:
            raise RefractiveIndexFormatError("Pole encountered in formula 8")
        rhs = c[0] + (c[1] * wl2) / denom + c[3] * wl2
        n2 = (1.0 + 2.0 * rhs) / (1.0 - rhs)
        return math.sqrt(max(n2, 0.0))

    if formula == 9:
        if len(c) < 6:
            raise RefractiveIndexFormatError("Formula 9 requires 6 coefficients")
        denom1 = wl2 - c[2]
        denom2 = (wl - c[4]) ** 2 + c[5]
        if denom1 == 0.0 or denom2 == 0.0:
            raise RefractiveIndexFormatError("Pole encountered in formula 9")
        n2 = c[0] + c[1] / denom1 + (c[3] * (wl - c[4])) / denom2
        return math.sqrt(max(n2, 0.0))

    raise RefractiveIndexFormatError(f"Unsupported formula {formula}")


def _build_resolved_table(
    entries: Sequence[MaterialDataEntry],
) -> tuple[tuple[float, float, float], ...]:
    formula_entry = next((e for e in entries if e.formula is not None), None)
    nk_entry = next((e for e in entries if e.kind == "tabulated nk"), None)
    n_entry = next((e for e in entries if e.kind == "tabulated n"), None)
    k_entry = next((e for e in entries if e.kind == "tabulated k"), None)

    if nk_entry is not None and nk_entry.table:
        return tuple(
            (float(row[0]), float(row[1]), float(row[2]))
            for row in nk_entry.table
        )

    k_wls = (
        np.array([row[0] for row in k_entry.table], dtype=float)
        if (k_entry and k_entry.table)
        else None
    )
    k_vals = (
        np.array([row[1] for row in k_entry.table], dtype=float)
        if (k_entry and k_entry.table)
        else None
    )

    def _interp_k(wl: float) -> float:
        if k_wls is None or k_vals is None:
            return 0.0
        if wl < k_wls[0] or wl > k_wls[-1]:
            return 0.0
        return float(np.interp(wl, k_wls, k_vals))

    if formula_entry is not None and formula_entry.formula is not None:
        if formula_entry.wavelength_range is not None:
            low, high = formula_entry.wavelength_range
        elif k_wls is not None and len(k_wls) >= 2:
            low, high = float(k_wls[0]), float(k_wls[-1])
        else:
            low, high = 0.2, 2.0

        grid = np.linspace(low, high, 401, dtype=float)
        rows: list[tuple[float, float, float]] = []
        for wl in grid:
            wl_f = float(wl)
            n_val = evaluate_dispersion_formula(
                formula_entry.formula, formula_entry.coefficients, wl_f
            )
            rows.append((wl_f, n_val, _interp_k(wl_f)))
        return tuple(rows)

    if n_entry is not None and n_entry.table:
        return tuple(
            (float(row[0]), float(row[1]), _interp_k(float(row[0])))
            for row in n_entry.table
        )

    if k_entry is not None and k_entry.table:
        return tuple(
            (float(row[0]), 1.0, float(row[1]))
            for row in k_entry.table
        )

    return ()


def parse_refractiveindex_yaml(
    path: str | Path,
    root: str | Path | None = None,
) -> MaterialRecord:
    path = Path(path)

    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise RefractiveIndexFormatError(
            f"Cannot read {path}: {exc}"
        ) from exc

    if not isinstance(document, dict):
        raise RefractiveIndexFormatError(
            f"{path}: YAML root must be a mapping"
        )

    raw_data = document.get("DATA")
    if not isinstance(raw_data, list) or not raw_data:
        raise RefractiveIndexFormatError(
            f"{path}: DATA must be a non-empty list"
        )

    entries: list[MaterialDataEntry] = []

    for item in raw_data:
        if not isinstance(item, dict):
            raise RefractiveIndexFormatError(
                f"{path}: invalid DATA entry"
            )

        kind = str(item.get("type", "")).strip().lower()

        if kind.startswith("formula "):
            try:
                formula = int(kind.split()[-1])
            except ValueError as exc:
                raise RefractiveIndexFormatError(
                    f"{path}: invalid formula type {kind}"
                ) from exc

            if formula not in range(1, 10):
                raise RefractiveIndexFormatError(
                    f"{path}: unsupported formula {formula}"
                )

            coefficients = _numbers(item.get("coefficients", ""))
            if not coefficients:
                raise RefractiveIndexFormatError(
                    f"{path}: formula has no coefficients"
                )

            entries.append(
                MaterialDataEntry(
                    kind=kind,
                    formula=formula,
                    wavelength_range=_range(item.get("wavelength_range")),
                    coefficients=coefficients,
                )
            )

        elif kind in ("tabulated nk", "tabulated n", "tabulated k"):
            entries.append(
                MaterialDataEntry(
                    kind=kind,
                    wavelength_range=None,
                    table=_table(item.get("data", "")),
                )
            )

        else:
            raise RefractiveIndexFormatError(
                f"{path}: unsupported DATA type '{kind}'"
            )

    if root is not None:
        try:
            source_path = str(path.resolve().relative_to(Path(root).resolve()))
        except ValueError:
            source_path = str(path)
    else:
        source_path = str(path)

    references = str(document.get("REFERENCES", "") or "")
    notes = str(
        document.get("NOTES", document.get("COMMENTS", "")) or ""
    )
    author = str(document.get("AUTHOR", "") or "")

    specs = document.get("SPECS", {})
    conditions = document.get("CONDITIONS", {})

    metadata = []
    for group_name, group in (
        ("SPECS", specs),
        ("CONDITIONS", conditions),
    ):
        if isinstance(group, dict):
            for key, value in group.items():
                metadata.append((f"{group_name}.{key}", str(value)))

    relative = Path(source_path)
    parts = relative.parts

    if len(parts) >= 4:
        shelf = parts[-4]
        book = parts[-3]
        name = f"{book} — {path.stem} [{shelf}]"
    else:
        name = path.stem

    resolved_table = _build_resolved_table(entries)
    if resolved_table:
        mid = resolved_table[len(resolved_table) // 2]
        const_n, const_k = mid[1], mid[2]
    else:
        const_n, const_k = 1.0, 0.0

    return MaterialRecord(
        name=name,
        const_n=const_n,
        const_k=const_k,
        comments=tuple(notes.splitlines()),
        table=resolved_table,
        data_entries=tuple(entries),
        references=references,
        notes=notes,
        author=author,
        source_path=source_path,
        specs=tuple(metadata),
    )


def load_refractiveindex_database(
    path: str | Path,
) -> list[MaterialRecord]:
    path = Path(path)

    if path.is_file():
        return [parse_refractiveindex_yaml(path)]

    if not path.is_dir():
        raise FileNotFoundError(path)

    files = sorted(
        list(path.rglob("*.yml")) + list(path.rglob("*.yaml"))
    )

    files = [
        item for item in files
        if "data-nk" in item.parts
    ]

    if not files:
        raise RefractiveIndexFormatError(
            "No YAML files from data-nk were found. "
            "Select the extracted RefractiveIndex.INFO database folder."
        )

    records = []
    errors = []

    for file in files:
        try:
            records.append(parse_refractiveindex_yaml(file, root=path))
        except RefractiveIndexFormatError as exc:
            errors.append(str(exc))

    if not records:
        raise RefractiveIndexFormatError(
            "No materials could be imported:\n" + "\n".join(errors[:10])
        )

    return records
