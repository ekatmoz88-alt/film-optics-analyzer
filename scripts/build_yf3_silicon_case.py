from __future__ import annotations

import csv
import os
from pathlib import Path

import numpy as np

BASE = Path(os.environ.get("FILM_OPTICS_DATA_DIR", "data/raw"))
OUT = Path("examples/cases/yf3-silicon")

SOURCES = {
    "YF3 on Si": {
        "R": BASE / "YF3 over Si_30% filmed side REFL  AOI=11.txt",
        "T": BASE / "YF3 over Si_30%film TR  AOI=11.txt",
    },
    "ИК YBaF": {
        "R": BASE / "ИК YBaF/refl_coated_Si_coated_side_AOI=11.txt",
        "T": BASE / "ИК YBaF/TR_coated_sample_AOI=11.txt",
    },
}

DISPERSION = BASE / "ИК YBaF/Дисперсия_n_и_k.txt"
TARGET_NM = 2930.0


def read_numeric(path: Path, columns: int) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Не найден исходный файл: {path}")

    rows = []
    for line_number, line in enumerate(
        path.read_text(encoding="ascii").splitlines(), 1
    ):
        try:
            values = [float(value) for value in line.split()]
        except ValueError:
            continue

        if len(values) != columns:
            raise ValueError(
                f"{path}, строка {line_number}: "
                f"ожидалось {columns} столбцов, получено {len(values)}"
            )

        if not np.all(np.isfinite(values)):
            raise ValueError(f"{path}, строка {line_number}: NaN или Inf")

        rows.append(values)

    if not rows:
        raise ValueError(f"В файле нет числовых строк: {path}")

    data = np.asarray(rows, dtype=float)
    data = data[np.argsort(data[:, 0])]

    if np.any(np.diff(data[:, 0]) <= 0):
        raise ValueError(f"Повторяющиеся или некорректные X в {path}")

    return data


def at_wavelength(data: np.ndarray, wavelength_nm: float) -> float:
    if not data[0, 0] <= wavelength_nm <= data[-1, 0]:
        raise ValueError("Целевая длина волны вне диапазона измерений")
    return float(np.interp(wavelength_nm, data[:, 0], data[:, 1]))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    dispersion = read_numeric(DISPERSION, 3)
    if np.any(dispersion[:, 0] <= 0):
        raise ValueError("Некорректная длина волны в таблице дисперсии")

    # Исходная дисперсия записана в nm. В проекте единица длины волны — um.
    dispersion_um = dispersion.copy()
    dispersion_um[:, 0] /= 1000.0

    with (OUT / "film-dispersion.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["wavelength_um", "n", "k"])
        writer.writerows(dispersion_um.tolist())

    report = [
        "# YF3 on Silicon — experimental case",
        "",
        "## Назначение",
        "",
        ("Анализ экспериментальных спектров отражения и пропускания "
         "покрытия на кремниевой подложке в ИК-диапазоне."),
        "",
        "## Исходные данные",
        "",
        f"- Дисперсия n и k: `{DISPERSION.name}`",
        f"- Точка сравнения: {TARGET_NM:.0f} nm ({TARGET_NM / 1000:.3f} µm)",
        "- Угол измерения: AOI = 11° (из имён файлов)",
        ("- Значения R и T в исходных файлах рассматриваются как доли, "
         "а не проценты."),
        "- Исходные файлы не изменялись.",
        "",
        "## Дисперсия",
        "",
        f"- Точек: {len(dispersion)}",
        f"- Диапазон: {dispersion[0, 0]:.0f}–{dispersion[-1, 0]:.0f} nm",
        f"- n: {dispersion[:, 1].min():.6f}–{dispersion[:, 1].max():.6f}",
        f"- k: {dispersion[:, 2].min():.6f}–{dispersion[:, 2].max():.6f}",
        "- Данные сохранены в `film-dispersion.csv` с переводом nm в µm.",
        "",
        "## Экспериментальные результаты",
        "",
        "| Набор | R | T | A = 1 − R − T | Потери, % |",
        "|---|---:|---:|---:|---:|",
    ]

    all_rows = []
    results = {}

    for dataset, paths in SOURCES.items():
        reflectance = read_numeric(paths["R"], 2)
        transmittance = read_numeric(paths["T"], 2)

        if not (
            reflectance[0, 0] <= TARGET_NM <= reflectance[-1, 0]
            and transmittance[0, 0] <= TARGET_NM <= transmittance[-1, 0]
        ):
            raise ValueError(f"{dataset}: 2930 nm вне диапазона измерений")

        r = at_wavelength(reflectance, TARGET_NM)
        t = at_wavelength(transmittance, TARGET_NM)
        a = 1.0 - r - t

        if not (0 <= r <= 1 and 0 <= t <= 1):
            raise ValueError(f"{dataset}: R или T вне диапазона 0..1")

        results[dataset] = (r, t, a)
        report.append(
            f"| {dataset} | {r:.6f} | {t:.6f} | {a:.6f} | {a * 100:.2f}% |"
        )

        for quantity, data in (("R", reflectance), ("T", transmittance)):
            for wavelength, value in data:
                all_rows.append(
                    [dataset, quantity, wavelength, value]
                )

    with (OUT / "measurements.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["dataset", "quantity", "wavelength_nm", "value"])
        writer.writerows(all_rows)

    report.extend([
        "",
        "## Сопоставление с документом TFCalc",
        "",
        "В документе `ИК_диапазон.Поглощение.docx` указаны:",
        "",
        "- R = 0.342",
        "- T = 0.431",
        "- A = 1 − R − T = 0.227 (22.7%)",
        "",
        ("Эти значения не совпадают с двумя наборами измерений выше. "
         "Документальные значения сохранены как отдельный расчёт TFCalc; "
         "они не подменяют экспериментальные измерения."),
        "",
        "## Ограничения",
        "",
        "- Спектры R и T взяты из разных файлов и сохранены раздельно.",
        "- Значения в точке 2930 nm получены линейной интерполяцией.",
        ("- Таблица n,k взята из файла `Дисперсия_n_и_k.txt`; "
         "её принадлежность именно слою YF3 пока не подтверждена."),
        ("- Для полноценного расчёта методом матриц переноса нужны "
         "подтверждённые материалы подложки и слоёв, а также толщины."),
        ("- Экспериментальные данные сами по себе не доказывают "
         "соответствие модели TFCalc."),
        "",
        "## Файлы кейса",
        "",
        "- `measurements.csv` — экспериментальные спектры R и T.",
        "- `film-dispersion.csv` — таблица n,k в µm.",
        "- `spectra.svg` — график спектров.",
        "- `report.md` — этот отчёт.",
        "",
    ])

    # SVG-график без дополнительных библиотек.
    width, height = 1000, 620
    left, right, top, bottom = 85, 35, 45, 75
    x_min, x_max = 350.0, 7500.0
    y_min, y_max = 0.0, 1.0

    def px(x):
        return left + (x - x_min) / (x_max - x_min) * (
            width - left - right
        )

    def py(y):
        return height - bottom - (y - y_min) / (y_max - y_min) * (
            height - top - bottom
        )

    svg = [
        (f'<svg xmlns="http://www.w3.org/2000/svg" '
         f'width="{width}" height="{height}" viewBox="0 0 {width} {height}">'),
        '<rect width="100%" height="100%" fill="white"/>',
        ('<text x="500" y="25" text-anchor="middle" '
         'font-size="19">Measured reflectance and transmittance</text>'),
    ]

    for tick in np.linspace(0, 1, 6):
        y = py(tick)
        svg.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" '
            f'y2="{y:.1f}" stroke="#dddddd"/>'
        )
        svg.append(
            f'<text x="{left-12}" y="{y+5:.1f}" text-anchor="end" '
            f'font-size="13">{tick:.1f}</text>'
        )

    for tick in np.linspace(500, 7000, 7):
        x = px(tick)
        svg.append(
            f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" '
            f'y2="{height-bottom}" stroke="#eeeeee"/>'
        )
        svg.append(
            f'<text x="{x:.1f}" y="{height-bottom+24}" '
            f'text-anchor="middle" font-size="13">{tick:.0f}</text>'
        )

    styles = {
        ("YF3 on Si", "R"): "#2563eb",
        ("YF3 on Si", "T"): "#16a34a",
        ("ИК YBaF", "R"): "#dc2626",
        ("ИК YBaF", "T"): "#9333ea",
    }

    for dataset, paths in SOURCES.items():
        for quantity, path in paths.items():
            data = read_numeric(path, 2)
            points = " ".join(
                f"{px(x):.2f},{py(y):.2f}" for x, y in data
            )
            color = styles[(dataset, quantity)]
            svg.append(
                f'<polyline points="{points}" fill="none" '
                f'stroke="{color}" stroke-width="1.5"/>'
            )

    svg.extend([
        (f'<line x1="{px(TARGET_NM):.1f}" y1="{top}" '
         f'x2="{px(TARGET_NM):.1f}" y2="{height-bottom}" '
         'stroke="#555" stroke-dasharray="6 5"/>'),
        (f'<text x="{px(TARGET_NM)+7:.1f}" y="{top+18}" '
         'font-size="13">2930 nm</text>'),
        (f'<text x="{(left+width-right)/2}" y="{height-18}" '
         'text-anchor="middle" font-size="15">Wavelength, nm</text>'),
        (f'<text x="20" y="{height/2}" transform="rotate(-90 20 {height/2})" '
         'text-anchor="middle" font-size="15">R / T (fraction)</text>'),
    ])

    legend = [
        ("YF3 on Si — R", "#2563eb"),
        ("YF3 on Si — T", "#16a34a"),
        ("ИК YBaF — R", "#dc2626"),
        ("ИК YBaF — T", "#9333ea"),
    ]
    for index, (label, color) in enumerate(legend):
        x = 110 + index * 205
        svg.append(
            f'<line x1="{x}" y1="{height-48}" x2="{x+25}" '
            f'y2="{height-48}" stroke="{color}" stroke-width="3"/>'
        )
        svg.append(
            f'<text x="{x+32}" y="{height-43}" font-size="12">{label}</text>'
        )

    svg.append("</svg>")
    (OUT / "spectra.svg").write_text("\n".join(svg), encoding="utf-8")

    (OUT / "report.md").write_text("\n".join(report), encoding="utf-8")

    print(f"Кейс создан: {OUT}")
    print(f"Спектральных точек: {len(all_rows)}")
    for dataset, (r, t, a) in results.items():
        print(
            f"{dataset}: R={r:.6f}, T={t:.6f}, "
            f"A={a:.6f} ({a * 100:.2f}%)"
        )
    print("Созданы: report.md, measurements.csv, film-dispersion.csv, spectra.svg")


if __name__ == "__main__":
    main()
