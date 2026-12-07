from __future__ import annotations

import argparse
from pathlib import Path

from film_optics.importers.dan import parse_dan
from film_optics.importers.material_dat import load_material_dat
from film_optics.materials import OpticalMaterial


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect Material.dat and FilmMgr DAN files"
    )
    parser.add_argument("--materials", required=True, type=Path)
    parser.add_argument("--dan", required=True, type=Path, nargs="+")
    args = parser.parse_args()

    print("=== MATERIAL.DAT ===")
    records = load_material_dat(args.materials)
    materials = {
        record.name: OpticalMaterial(record)
        for record in records
    }

    print(f"Materials found: {len(records)}")
    for record in records:
        print(
            f"- {record.name}: "
            f"ConstN={record.const_n}, "
            f"ConstK={record.const_k}, "
            f"table points={len(record.table)}"
        )

    for path in args.dan:
        print(f"\n=== DAN: {path.name} ===")
        project = parse_dan(path, materials=materials)

        print(f"Ambient: {project.space}")
        print(f"Substrate: {project.substrate}")
        print(f"Lambda main: {project.lambda_main} μm")
        print(
            f"Spectrum: {project.lambda_min}–"
            f"{project.lambda_max} μm, "
            f"{project.spectral_points} points"
        )
        print(f"Layers: {len(project.layers)}")
        print(f"Optical thickness: {project.optical_thickness}")

        for number, layer in enumerate(project.layers, start=1):
            print(
                f"  {number}. {layer.material}: "
                f"source={layer.raw_thickness}, "
                f"thickness={layer.thickness:.8f} μm"
            )


if __name__ == "__main__":
    main()
