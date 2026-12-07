# Film Optics Analyzer

**Русская версия:**
[docs/README.ru.md](docs/README.ru.md) | **Architecture and Diagrams:** [docs/architecture.md](docs/architecture.md)

Analysis, local thickness optimization, sensitivity derivatives, and Monte Carlo stability modeling for multilayer optical thin-film coatings.

## Architecture Pipeline

```mermaid
flowchart LR
    A["Material.dat (Delphi Binary)"] --> B["OpticalMaterial (Linear / Spline)"]
    C[".dan Project (Windows-1251)"] --> D["DanProject (Reversed Stack)"]
    B --> E["Transfer Matrix Core (R/T)"]
    D --> E
    E --> F["Quality and Derivatives (Q)"]
    F --> G["L-BFGS-B Optimizer (d >= 0)"]
    F --> H["Monte Carlo Stability"]
    G --> I["CLI and PySide6 GUI (EN / RU)"]
    H --> I
```

## Quick Start

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev,desktop]"
.venv/bin/pytest -v
```

### CLI Usage

```bash
.venv/bin/film-optics --materials Material.dat --dan sample.dan --lang en --optimize --mc-sigma 0.002 --mc-attempts 100
```

### Desktop GUI (EN / RU)

```bash
.venv/bin/film-optics-gui
```
