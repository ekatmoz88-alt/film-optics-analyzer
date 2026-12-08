# Film Optics Analyzer

Python application for analysis and simulation of multilayer optical thin-film coatings.

**Documentation:** [Русская версия](docs/README.ru.md) | [Architecture](docs/architecture.md)

## Capabilities

- Import of legacy Delphi Material.dat material databases.
- YAML material database with preserved source versions and optical data.
- Import of legacy .dan project files.
- Constant and tabulated complex refractive-index models.
- Linear interpolation of tabulated optical constants.
- Transfer-matrix calculations of reflectance and transmittance.
- Spectral calculations and CSV/SVG export.
- Quality-function analysis, thickness derivatives and local optimization.
- Monte Carlo stability analysis.
- Command-line interface and optional desktop GUI.

The RefractiveIndex.INFO importer preserves formula coefficients and tabulated data. Evaluation of formula-based dispersion models 1–9 is not implemented.

## Installation

Python 3.11 or newer is required.

    python3 -m venv .venv
    .venv/bin/python -m pip install -e ".[dev]"

For the optional desktop interface:

    .venv/bin/python -m pip install -e ".[dev,desktop]"

## Tests

    .venv/bin/python -m pytest -v
    .venv/bin/ruff check src tests

## Command-line interface

    .venv/bin/film-optics --help

Example:

    .venv/bin/film-optics \
      --materials data/materials/legacy-materials.yaml \
      --dan path/to/project.dan \
      --lang en

## Desktop interface

    .venv/bin/film-optics-gui

## Examples

- examples/cases/a05 — calculated spectrum for normal incidence and TE polarization. Independent validation against FilmMgr has not been performed.
- examples/cases/yf3-silicon — processed experimental measurements, not a complete transfer-matrix model.

See the individual reports for data sources and limitations.

## Continuous integration

GitHub Actions runs Ruff, the test suite, and Python source compilation on Python 3.11 and 3.12 for pushes and pull requests targeting `main`. A successful remote run is confirmed: [CI run #6](https://github.com/ekatmoz88-alt/film-optics-analyzer/actions/runs/48145429931) passed for commit `cc43800`.

## Data provenance and licensing

Redistribution rights for historical material data and processed experimental datasets require separate review.

No project license has been selected. The repository does not grant open-source redistribution permissions.
