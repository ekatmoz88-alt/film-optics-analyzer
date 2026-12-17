# Film Optics Analyzer (Анализатор оптических покрытий)

[![CI](https://github.com/ekatmoz88-alt/film-optics-analyzer/actions/workflows/ci.yml/badge.svg)](https://github.com/ekatmoz88-alt/film-optics-analyzer/actions/workflows/ci.yml)
[![Release](https://github.com/ekatmoz88-alt/film-optics-analyzer/actions/workflows/release.yml/badge.svg)](https://github.com/ekatmoz88-alt/film-optics-analyzer/actions/workflows/release.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)

Инженерное настольное и консольное приложение для матричного моделирования, анализа чувствительности, расчёта производственных допусков и оптимизации многослойных оптических покрытий.

**Документация:** [English README](../README.md) | [Архитектура](ARCHITECTURE.md)

## Основные возможности

- **Базы оптических материалов:** импорт бинарных баз Delphi `Material.dat`, структурированной библиотеки `legacy-materials.yaml` и YAML-файлов `RefractiveIndex.INFO` с вычислением дисперсионных формул типов 1–9 и табличных моделей $(n, k)$.
- **Совместимость с проектами FilmMgr (`.dan`):** чтение проектов в кодировке Windows-1251, поддержка сеток по длинам волн (`Lambdamkm=1`) и волновым числам (`Lambdamkm=0`), режима `Equivalent=1`, реперных точек `[Reper]` и диагностических предупреждений.
- **Матричный оптический расчёт:** точный расчёт энергетических коэффициентов отражения $R(\lambda)$, пропускания $T(\lambda)$ и поглощения $A(\lambda)$ для многослойных систем при нормальном и наклонном падении (TE/TM).
- **Оптимизация и анализ устойчивости:** расчёт функции качества $Q$, первых и вторых производных по толщинам, локальная оптимизация и статистическое моделирование допусков методом Монте-Карло.
- **Современный графический интерфейс и CLI:** светлая научная тема (`PySide6` + `pyqtgraph`), автозагрузка встроенной базы материалов, запуск эталонного демо-проекта `22.dan` в один клик, интерактивный конструктор слоёв, сравнение кривых «До / После оптимизации» и экспорт спектров в CSV/SVG.

## Быстрый старт

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[dev,desktop]"
```

Запуск графического интерфейса:

```bash
.venv/bin/film-optics-gui
```

Запуск консольного расчёта на эталонном проекте FilmMgr:

```bash
.venv/bin/film-optics \
  --materials data/materials/legacy-materials.yaml \
  --dan reference-data/metadata/22.dan \
  --lang ru
```

## Валидация и автоматизация (GitHub Actions)

- **Эталонная сверка с FilmMgr:** полное совпадение расчётного спектра $R(\%)$ и $T(\%)$ на всех 99 точках диапазона $8000\text{–}25000\text{ см}^{-1}$ с архивным расчётом `reference-data/expected-results/22.txt` (в пределах точности округления экспорта $\le 0.0015\%$).
- **Контур CI (`.github/workflows/ci.yml`):** при каждом `push` и `pull_request` проверяются линтер `ruff`, 55 тестов ядра и импортёров (Python 3.11 и 3.12), а также headless-тест графического интерфейса `PySide6` (`QT_QPA_PLATFORM=offscreen`).
- **Автоматическая сборка релизов (`.github/workflows/release.yml`):** при публикации тега `v*` собираются Python-пакеты (`wheel`/`sdist`) и автономные исполняемые файлы GUI для Linux и Windows с публикацией в **GitHub Releases**.

## Ссылки на продукт

- [Исходный код на GitHub](https://github.com/ekatmoz88-alt/film-optics-analyzer).
- [Скачать релиз v1.0.0](https://github.com/ekatmoz88-alt/film-optics-analyzer/releases/tag/v1.0.0).
- [Документация](README.ru.md) и [описание архитектуры](ARCHITECTURE.md).
- [Примеры расчётов](https://github.com/ekatmoz88-alt/film-optics-analyzer/tree/main/examples/cases).
- [Технические тесты и результаты CI](https://github.com/ekatmoz88-alt/film-optics-analyzer/actions/workflows/ci.yml).
