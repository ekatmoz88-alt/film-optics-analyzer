from __future__ import annotations

import re
from pathlib import Path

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

    if any(len(row) < 2 for row in rows):
        raise RefractiveIndexFormatError("Invalid tabulated data")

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

    return MaterialRecord(
        name=name,
        const_n=1.0,
        const_k=0.0,
        comments=tuple(notes.splitlines()),
        table=(),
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

    # Exclude nonlinear n2 datasets.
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
