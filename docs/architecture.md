# Архитектура Film Optics Analyzer

Документ описывает фактические программные модули и направление передачи данных. Он не утверждает полную совместимость со всеми версиями FilmMgr.

## Поток обработки

```mermaid
flowchart TD
    subgraph Input["Входные данные"]
        MAT["Material.dat"]
        DAN["FilmMgr .dan"]
    end

    subgraph Import["Импорт"]
        MDI["importers/material_dat.py<br/>Delphi binary reader"]
        DANI["importers/dan.py<br/>Windows-1251 text parser"]
    end

    subgraph Materials["Модель материалов"]
        OM["materials/optical_material.py<br/>constant n,k / tabulated n,k"]
        DISP["materials/dispersion.py<br/>tabular interpolation"]
    end

    subgraph Calculation["Расчёт"]
        TM["core/transfer_matrix.py<br/>R/T, TE/TM"]
        SPEC["core/spectrum.py<br/>wavelength grid and spectrum"]
    end

    subgraph Analysis["Анализ"]
        Q["analysis/quality.py"]
        DER["Derivative analysis"]
        OPT["optimization/local.py<br/>L-BFGS-B"]
        MC["simulation/monte_carlo.py"]
    end

    subgraph UI["Пользовательские интерфейсы"]
        CLI["CLI"]
        GUI["ui/app.py"]
    end

    MAT --> MDI
    MDI --> OM
    DAN --> DANI
    OM --> DANI
    DANI --> SPEC
    OM --> SPEC
    DISP --> SPEC
    TM --> SPEC
    SPEC --> Q
    Q --> DER
    Q --> OPT
    Q --> MC
    SPEC --> MC
    CLI --> MDI
    CLI --> DANI
    CLI --> SPEC
    GUI --> MDI
    GUI --> DANI
    GUI --> SPEC
    GUI --> Q
    GUI --> OPT
    GUI --> MC
```

## Основные модули

| Модуль | Назначение |
|---|---|
| `importers/material_dat.py` | Чтение бинарного потока Material.dat и создание записей материалов |
| `importers/dan.py` | Разбор секций и параметров текстового проекта FilmMgr |
| `materials/optical_material.py` | Проверка и получение постоянных или табличных значений n и k |
| `materials/dispersion.py` | Интерполяция табличных оптических данных |
| `core/transfer_matrix.py` | Расчёт энергетических коэффициентов отражения и пропускания |
| `core/spectrum.py` | Построение сетки длин волн и спектра проекта |
| `analysis/quality.py` | Функция качества по целевому R или T |
| Анализ производных | Расчёт первых и вторых производных функции качества по толщине слоёв |
| `optimization/local.py` | Локальная оптимизация толщин методом L-BFGS-B |
| `simulation/monte_carlo.py` | Статистическое моделирование возмущений толщины |
| `ui/app.py` | Настольный интерфейс |

## Важные границы

- Импорт материала и импорт проекта — разные процессы. Импортёр `.dan` использует модель `OpticalMaterial`, когда для пересчёта оптической толщины требуется показатель преломления.
- Табличная дисперсия интерполируется только в пределах диапазона исходной таблицы.
- Расчётный модуль получает параметры угла и поляризации явно; значения по умолчанию не следует трактовать как параметры каждого исторического проекта.
- Наличие отдельного модуля или параметра не подтверждает полную совместимость со всеми исходными файлами и версиями FilmMgr.
