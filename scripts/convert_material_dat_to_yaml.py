from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import yaml

from film_optics.importers.material_dat import load_material_dat


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert one or more Delphi Material.dat archives "
            "to the legacy materials YAML database."
        )
    )
    parser.add_argument(
        "--source",
        dest="sources",
        action="append",
        nargs=3,
        required=True,
        metavar=("YEAR", "LABEL", "PATH"),
        help=(
            "Source archive: YEAR LABEL PATH. "
            "Repeat this option to process multiple archives."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/materials/legacy-materials.yaml"),
        help="Output YAML path (default: %(default)s).",
    )
    return parser.parse_args()


def make_source(year: str, label: str, source_hash: str) -> dict:
    return {
        "format": "Material.dat",
        "year": year,
        "label": label,
        "sha256": source_hash,
    }


def record_to_dict(record, source: dict) -> dict:
    return {
        "name": record.name,
        "original_name": record.name,
        "source": source,
        "sources": [source.copy()],
        "optical_constants": {
            "n": record.const_n,
            "k": record.const_k,
        },
        "comments": list(record.comments),
        "data": {
            "type": "tabulated nk" if record.table else "constant nk",
            "wavelength_unit": "um",
            "values": [list(row) for row in record.table],
        },
    }


def main() -> None:
    args = parse_args()
    output: Path = args.output

    result = []
    records_by_original_name = {}
    used_names = set()
    statistics = {}

    for year, label, source_path in args.sources:
        path = Path(source_path)
        if not path.is_file():
            raise FileNotFoundError(f"Source file not found: {path}")

        raw = path.read_bytes()
        source_hash = hashlib.sha256(raw).hexdigest()
        source = make_source(year, label, source_hash)
        records = load_material_dat(path)

        added = 0
        merged = 0

        for record in records:
            original_name = record.name
            variants = records_by_original_name.setdefault(
                original_name, []
            )

            # Fully identical records share one material entry and retain
            # every source archive in the sources list.
            identical = next(
                (
                    item
                    for existing_record, item in variants
                    if existing_record == record
                ),
                None,
            )

            if identical is not None:
                identical["sources"].append(source.copy())
                merged += 1
                continue

            # Different records with the same original name remain separate
            # variants; no measurements are averaged or discarded.
            if not variants:
                name = original_name
            else:
                name = f"{original_name} [archive {year}]"

                suffix = 2
                while name in used_names:
                    name = f"{original_name} [archive {year} {suffix}]"
                    suffix += 1

            item = record_to_dict(record, source)
            item["name"] = name

            result.append(item)
            variants.append((record, item))
            used_names.add(name)
            added += 1

        statistics[year] = {
            "source_records": len(records),
            "added": added,
            "identical_merged": merged,
        }

    document = {
        "schema_version": 1,
        "database": "Film Optics Analyzer legacy materials",
        "description": (
            "Converted from original Delphi Material.dat files. "
            "Original measurements and all source versions are preserved."
        ),
        "materials_count": len(result),
        "materials": result,
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        yaml.safe_dump(
            document,
            allow_unicode=True,
            sort_keys=False,
            width=100,
        ),
        encoding="utf-8",
    )

    print(f"YAML created: {output}")
    print(f"Total materials: {len(result)}")

    for year, stats in statistics.items():
        print(
            f"{year}: source={stats['source_records']}, "
            f"added={stats['added']}, "
            f"identical merged={stats['identical_merged']}"
        )


if __name__ == "__main__":
    main()
