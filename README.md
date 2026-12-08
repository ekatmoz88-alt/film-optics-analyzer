# Film Optics Analyzer

[![CI](https://https://github.comekatmoz88-alt/film-optics-analyzer/actions/workflows/ci.yml/badge.svg)](https://https://github.comekatmoz88-alt/film-optics-analyzer/actions/workflows/ci.yml)
[![Release](https://https://github.comekatmoz88-alt/film-optics-analyzer/actions/workflows/release.yml/badge.svg)](https://https://github.comekatmoz88-alt/film-optics-analyzer/actions/workflows/release.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)

Desktop and CLI engineering suite for transfer-matrix simulation, sensitivity analysis, tolerance modeling, and optimization of multilayer optical thin-film coatings.

**Documentation:** [Русская версия](docs/README.ru.md) | [Architecture](docs/ARCHITECTURE.md)

## Key Capabilities

- **Materials Databases:** Import legacy Delphi `Material.dat` binary databases, curated `legacy-materials.yaml` libraries, and `RefractiveIndex.INFO` YAML datasets with full evaluation of dispersion formulas 1–9 and tabulated `n, k` models.
- **FilmMgr `.dan` Compatibility:** Parse legacy `.dan` coating projects (Windows-1251), supporting both wavelength (`Lambdamkm=1`) and wavenumber (`Lambdamkm=0`) grids, `Equivalent=1` numeric layers, target `[Reper]` points, and structural diagnostics.
- **Transfer-Matrix Optical Engine:** Exact calculation of reflectance $R(\lambda)$, transmittance $T(\lambda)$, and absorption $A(\lambda)$ across arbitrary multilayer stacks and incidence angles (TE/TM).
- **Optimization & Sensitivity Analysis:** Quality-function evaluation, first/second thickness derivatives, local damped optimization, and Monte Carlo manufacturing tolerance simulation.
- **Modern Desktop GUI & CLI:** Light scientific interface (`PySide6` + `pyqtgraph`) with built-in YAML database autoloading, one-click demo project (`22.dan`), interactive layer stack builder, before/after optimization overlay, and CSV/SVG export.

## Quick Start

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[dev,desktop]"
```

Launch the desktop application:

```bash
.venv/bin/film-optics-gui
```

Run a CLI calculation on the validated FilmMgr reference project:

```bash
.venv/bin/film-optics \
  --materials data/materials/legacy-materials.yaml \
  --dan reference-data/metadata/22.dan \
  --lang en
```

## Validation & Automated Testing

- **FilmMgr 99-Point Regression:** Verified against historical FilmMgr output (`reference-data/expected-results/22.txt`) across the full $8000\text{–}25000\text{ cm}^{-1}$ range within export rounding tolerance (`<= 0.0015%`).
- **Continuous Integration:** GitHub Actions runs `ruff`, `pytest` (55 unit, importer, optical, and headless `PySide6` GUI workflow tests), and `compileall` on Python 3.11 and 3.12.
- **Automated Releases:** Pushing a `v*` tag builds Python wheels and standalone GUI executables for Linux and Windows via `.github/workflows/release.yml`.

```bash
.venv/bin/ruff check src tests
.venv/bin/pytest -v
```

## Data Provenance & Licensing

Historical material tables and reference spectra are preserved with source metadata for engineering validation. Redistribution rights for third-party historical datasets require separate review.
