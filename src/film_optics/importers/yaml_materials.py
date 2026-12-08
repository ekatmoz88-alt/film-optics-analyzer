from __future__ import annotations

from pathlib import Path

import yaml

from film_optics.importers.material_dat import MaterialRecord


class YAMLMaterialsError(ValueError):
    """Invalid Film Optics Analyzer materials YAML."""


def _number(value: object, field: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise YAMLMaterialsError(f"Invalid number in {field}: {value!r}") from exc

    if not __import__("math").isfinite(result):
        raise YAMLMaterialsError(f"Non-finite number in {field}")

    return result


def load_legacy_materials_yaml(
    path: str | Path,
) -> list[MaterialRecord]:
    path = Path(path)

    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise YAMLMaterialsError(f"Cannot read {path}: {exc}") from exc

    if not isinstance(document, dict):
        raise YAMLMaterialsError("YAML root must be a mapping")

    materials = document.get("materials")
    if not isinstance(materials, list):
        raise YAMLMaterialsError("'materials' must be a list")

    records = []
    names = set()

    for index, item in enumerate(materials):
        prefix = f"materials[{index}]"

        if not isinstance(item, dict):
            raise YAMLMaterialsError(f"{prefix} must be a mapping")

        name = item.get("name")
        if not isinstance(name, str) or not name.strip():
            raise YAMLMaterialsError(f"{prefix}: missing material name")

        if name in names:
            raise YAMLMaterialsError(f"Duplicate material name: {name}")
        names.add(name)

        constants = item.get("optical_constants")
        if not isinstance(constants, dict):
            raise YAMLMaterialsError(f"{prefix}: invalid optical_constants")

        n = _number(constants.get("n"), f"{prefix}.optical_constants.n")
        k = _number(constants.get("k"), f"{prefix}.optical_constants.k")

        data = item.get("data")
        if not isinstance(data, dict):
            raise YAMLMaterialsError(f"{prefix}: invalid data")

        if data.get("type") not in ("constant nk", "tabulated nk"):
            raise YAMLMaterialsError(
                f"{prefix}: unsupported data type {data.get('type')!r}"
            )

        if data.get("wavelength_unit") != "um":
            raise YAMLMaterialsError(
                f"{prefix}: expected wavelength unit 'um'"
            )

        raw_values = data.get("values", [])
        if not isinstance(raw_values, list):
            raise YAMLMaterialsError(f"{prefix}: data.values must be a list")

        table = []
        previous_wavelength = 0.0

        for row_index, row in enumerate(raw_values):
            if not isinstance(row, (list, tuple)) or len(row) != 3:
                raise YAMLMaterialsError(
                    f"{prefix}: row {row_index} must contain wavelength, n and k"
                )

            wavelength, row_n, row_k = (
                _number(value, f"{prefix}.data.values[{row_index}]")
                for value in row
            )

            if wavelength <= previous_wavelength:
                raise YAMLMaterialsError(
                    f"{prefix}: wavelengths must be positive and increasing"
                )

            previous_wavelength = wavelength
            table.append((wavelength, row_n, row_k))

        if data["type"] == "constant nk" and table:
            raise YAMLMaterialsError(
                f"{prefix}: constant nk data cannot contain a table"
            )

        if data["type"] == "tabulated nk" and not table:
            raise YAMLMaterialsError(
                f"{prefix}: tabulated nk data requires values"
            )

        comments = item.get("comments", [])
        if not isinstance(comments, list) or not all(
            isinstance(comment, str) for comment in comments
        ):
            raise YAMLMaterialsError(f"{prefix}: comments must be strings")

        source = item.get("source")
        sources = item.get("sources", [])

        if source is not None and not isinstance(source, dict):
            raise YAMLMaterialsError(f"{prefix}: source must be a mapping")

        if not isinstance(sources, list) or not all(
            isinstance(source_item, dict) for source_item in sources
        ):
            raise YAMLMaterialsError(f"{prefix}: sources must be a list of mappings")

        records.append(
            MaterialRecord(
                name=name,
                const_n=n,
                const_k=k,
                comments=tuple(comments),
                table=tuple(table),
                source=source,
                sources=tuple(sources),
            )
        )

    declared_count = document.get("materials_count")
    if declared_count is not None and declared_count != len(records):
        raise YAMLMaterialsError(
            f"materials_count says {declared_count}, "
            f"but found {len(records)} records"
        )

    return records
