# System Architecture & Calculation Pipeline

```mermaid
flowchart TD
    subgraph Importers
        MD[importers/material_dat.py]
        DN[importers/dan.py]
    end
    subgraph Materials
        DP[materials/dispersion.py]
        OM[materials/optical_material.py]
    end
    subgraph Core
        TM[core/transfer_matrix.py]
        SP[core/spectrum.py]
    end
    subgraph Analysis & Simulation
        QL[analysis/quality.py]
        SN[analysis/sensitivity.py]
        OP[optimization/local.py]
        MC[simulation/monte_carlo.py]
    end
    subgraph Interfaces
        CLI[cli.py]
        UI[ui/app.py]
        I18N[i18n.py EN/RU]
    end

    MD --> OM
    DP --> OM
    OM --> DN
    OM --> SP
    DN --> SP
    TM --> SP
    SP --> QL
    QL --> SN
    QL --> OP
    SP --> MC
    QL --> MC
    I18N --> CLI
    I18N --> UI
    SN --> CLI
    OP --> CLI
    MC --> CLI
    SN --> UI
    OP --> UI
    MC --> UI
```
