from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from film_optics.analysis.quality import QualityTarget
from film_optics.analysis.sensitivity import compute_quality_derivatives
from film_optics.core.spectrum import (
    SpectrumData,
    build_films_table,
    compute_dan_spectrum,
)
from film_optics.i18n import tr
from film_optics.importers.dan import DanProject, parse_dan
from film_optics.importers.material_dat import load_material_dat
from film_optics.importers.yaml_materials import load_legacy_materials_yaml
from film_optics.materials.optical_material import OpticalMaterial
from film_optics.optimization.local import optimize_thicknesses
from film_optics.simulation.monte_carlo import run_monte_carlo

LIGHT_SCIENTIFIC_QSS = """
QMainWindow, QWidget#RootCentral {
    background-color: #F4F6F9;
    color: #0F172A;
    font-family: "Segoe UI", "Ubuntu", "Noto Sans", sans-serif;
    font-size: 13px;
}
QFrame#TopHeader, QFrame#Card {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
}
QLabel#AppTitleLabel { font-size: 17px; font-weight: 700; color: #0F172A; }
QLabel#AppSubtitleLabel { font-size: 12px; color: #64748B; }
QLabel#SectionTitle { font-size: 14px; font-weight: 600; color: #1E293B; }
QLabel#MetricBanner {
    background-color: #F8FAFC;
    border: 1px solid #CBD5E1;
    border-radius: 8px;
    padding: 8px 12px;
    font-family: "JetBrains Mono", "Consolas", monospace;
    font-size: 12px;
    color: #0F172A;
}
QLabel#WarningBanner {
    background-color: #FFFBEB;
    border: 1px solid #F59E0B;
    border-radius: 8px;
    padding: 8px 12px;
    color: #92400E;
    font-size: 12px;
}
QTabWidget::pane { border: none; background: transparent; margin-top: 6px; }
QTabBar::tab {
    background: #E2E8F0;
    color: #334155;
    padding: 9px 18px;
    margin-right: 6px;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
    font-weight: 600;
}
QTabBar::tab:selected {
    background: #FFFFFF;
    color: #1D4ED8;
    border: 1px solid #E2E8F0;
    border-bottom: 2px solid #2563EB;
}
QTabBar::tab:hover:!selected { background: #CBD5E1; }
QPushButton {
    background-color: #FFFFFF;
    color: #1E293B;
    border: 1px solid #CBD5E1;
    border-radius: 7px;
    padding: 7px 14px;
    font-weight: 600;
}
QPushButton:hover { background-color: #F1F5F9; border-color: #94A3B8; }
QPushButton#PrimaryButton {
    background-color: #2563EB;
    color: #FFFFFF;
    border: 1px solid #1D4ED8;
}
QPushButton#PrimaryButton:hover { background-color: #1D4ED8; }
QComboBox, QDoubleSpinBox, QSpinBox, QLineEdit {
    background-color: #FFFFFF;
    color: #0F172A;
    border: 1px solid #CBD5E1;
    border-radius: 6px;
    padding: 5px 9px;
    min-height: 22px;
}
QComboBox:focus, QDoubleSpinBox:focus, QSpinBox:focus, QLineEdit:focus {
    border: 1px solid #2563EB;
}
QTableWidget {
    background-color: #FFFFFF;
    alternate-background-color: #F8FAFC;
    gridline-color: #E2E8F0;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    selection-background-color: #DBEAFE;
    selection-color: #1E3A8A;
}
QHeaderView::section {
    background-color: #F1F5F9;
    color: #334155;
    font-weight: 600;
    padding: 7px 8px;
    border: none;
    border-bottom: 1px solid #CBD5E1;
    border-right: 1px solid #E2E8F0;
}
QFrame#StatusBarFrame {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
}
"""


def _configure_table(table: QTableWidget) -> None:
    table.setAlternatingRowColors(True)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.verticalHeader().setVisible(False)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)


def _style_plot(plot: pg.PlotWidget, x_label: str, y_label: str) -> None:
    plot.setBackground("#FFFFFF")
    plot.showGrid(x=True, y=True, alpha=0.22)
    plot.getPlotItem().getViewBox().setBorder(pg.mkPen("#CBD5E1", width=1))
    axis_pen = pg.mkPen("#64748B", width=1)
    text_color = "#1E293B"
    for side in ("bottom", "left"):
        ax = plot.getAxis(side)
        ax.setPen(axis_pen)
        ax.setTextPen(text_color)
    plot.setLabel("bottom", x_label, color=text_color)
    plot.setLabel("left", y_label, color=text_color)


class FilmOpticsWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.lang = "en"
        self.materials: dict[str, OpticalMaterial] = {}
        self.project: DanProject | None = None
        self.last_spectrum: SpectrumData | None = None
        self.setStyleSheet(LIGHT_SCIENTIFIC_QSS)

        central = QWidget()
        central.setObjectName("RootCentral")
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(14, 12, 14, 12)
        root_layout.setSpacing(10)

        header_card = QFrame()
        header_card.setObjectName("TopHeader")
        header_layout = QHBoxLayout(header_card)
        header_layout.setContentsMargins(14, 10, 14, 10)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        self.header_title = QLabel("Film Optics Analyzer")
        self.header_title.setObjectName("AppTitleLabel")
        self.header_subtitle = QLabel()
        self.header_subtitle.setObjectName("AppSubtitleLabel")
        title_col.addWidget(self.header_title)
        title_col.addWidget(self.header_subtitle)
        header_layout.addLayout(title_col)
        header_layout.addStretch()

        self.language_label = QLabel()
        self.language = QComboBox()
        self.language.addItem("English", "en")
        self.language.addItem("Русский", "ru")
        self.language.currentIndexChanged.connect(self.change_language)
        header_layout.addWidget(self.language_label)
        header_layout.addWidget(self.language)
        root_layout.addWidget(header_card)

        self.tabs = QTabWidget()
        root_layout.addWidget(self.tabs, stretch=1)

        status_card = QFrame()
        status_card.setObjectName("StatusBarFrame")
        status_layout = QHBoxLayout(status_card)
        status_layout.setContentsMargins(12, 6, 12, 6)
        self.status = QLabel()
        self.materials_badge = QLabel()
        self.materials_badge.setStyleSheet("color: #475569; font-weight: 600;")
        status_layout.addWidget(self.status)
        status_layout.addStretch()
        status_layout.addWidget(self.materials_badge)
        root_layout.addWidget(status_card)
        self.setCentralWidget(central)

        self.target = QComboBox()
        self.target.addItem("Reflection (R)", QualityTarget.REFLECTION)
        self.target.addItem("Transmission (T)", QualityTarget.TRANSMISSION)
        self.goal = QDoubleSpinBox()
        self.goal.setRange(0, 100)
        self.goal.setDecimals(2)
        self.goal.setValue(50.0)
        self.sigma = QDoubleSpinBox()
        self.sigma.setRange(0, 100)
        self.sigma.setDecimals(5)
        self.sigma.setSingleStep(0.0005)
        self.sigma.setValue(0.001)
        self.attempts = QSpinBox()
        self.attempts.setRange(1, 100000)
        self.attempts.setValue(100)

        self.build_materials_tab()
        self.build_spectrum_tab()
        self.build_analysis_tab()
        self._try_autoload_default_materials()
        self.change_language()

    def _default_yaml_path(self) -> Path | None:
        candidate = (
            Path(__file__).resolve().parents[3]
            / "data"
            / "materials"
            / "legacy-materials.yaml"
        )
        return candidate if candidate.is_file() else None

    def _try_autoload_default_materials(self) -> None:
        default_yaml = self._default_yaml_path()
        if default_yaml is not None:
            try:
                records = load_legacy_materials_yaml(default_yaml)
                self.materials = {r.name: OpticalMaterial(r) for r in records}
                self._refresh_material_table()
            except (OSError, ValueError):
                pass

    def build_materials_tab(self) -> None:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.setSpacing(10)

        toolbar_card = QFrame()
        toolbar_card.setObjectName("Card")
        toolbar = QHBoxLayout(toolbar_card)
        toolbar.setContentsMargins(12, 10, 12, 10)
        toolbar.setSpacing(8)

        self.builtin_yaml_button = QPushButton()
        self.builtin_yaml_button.setObjectName("PrimaryButton")
        self.builtin_yaml_button.clicked.connect(self.load_builtin_yaml)

        self.yaml_material_button = QPushButton()
        self.yaml_material_button.clicked.connect(self.load_yaml_materials)

        self.material_button = QPushButton()
        self.material_button.clicked.connect(self.load_materials)

        self.material_search = QLineEdit()
        self.material_search.setClearButtonEnabled(True)
        self.material_search.setMaximumWidth(260)
        self.material_search.textChanged.connect(self._refresh_material_table)

        toolbar.addWidget(self.builtin_yaml_button)
        toolbar.addWidget(self.yaml_material_button)
        toolbar.addWidget(self.material_button)
        toolbar.addStretch()
        toolbar.addWidget(self.material_search)
        layout.addWidget(toolbar_card)

        table_card = QFrame()
        table_card.setObjectName("Card")
        table_layout = QVBoxLayout(table_card)
        table_layout.setContentsMargins(12, 12, 12, 12)
        self.material_table = QTableWidget(0, 4)
        _configure_table(self.material_table)
        table_layout.addWidget(self.material_table)
        layout.addWidget(table_card, stretch=1)

        self.tabs.addTab(page, "")

    def build_spectrum_tab(self) -> None:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.setSpacing(10)

        controls_card = QFrame()
        controls_card.setObjectName("Card")
        controls = QHBoxLayout(controls_card)
        controls.setContentsMargins(12, 10, 12, 10)
        controls.setSpacing(8)

        self.project_button = QPushButton()
        self.project_button.clicked.connect(self.load_project)

        self.calculate_button = QPushButton()
        self.calculate_button.setObjectName("PrimaryButton")
        self.calculate_button.clicked.connect(self.calculate_spectrum)

        self.optimize_button = QPushButton()
        self.optimize_button.clicked.connect(self.optimize)

        self.export_csv_button = QPushButton()
        self.export_csv_button.clicked.connect(self.export_spectrum_csv)

        self.target_label = QLabel()
        self.goal_label = QLabel()

        controls.addWidget(self.project_button)
        controls.addWidget(self.calculate_button)
        controls.addWidget(self.optimize_button)
        controls.addWidget(self.export_csv_button)
        controls.addSpacing(10)
        controls.addWidget(self.target_label)
        controls.addWidget(self.target)
        controls.addWidget(self.goal_label)
        controls.addWidget(self.goal)
        controls.addStretch()
        layout.addWidget(controls_card)

        self.dan_warning_banner = QLabel()
        self.dan_warning_banner.setObjectName("WarningBanner")
        self.dan_warning_banner.setWordWrap(True)
        self.dan_warning_banner.setVisible(False)
        layout.addWidget(self.dan_warning_banner)

        splitter = QSplitter(Qt.Orientation.Vertical)

        plot_card = QFrame()
        plot_card.setObjectName("Card")
        plot_layout = QVBoxLayout(plot_card)
        plot_layout.setContentsMargins(12, 10, 12, 10)
        self.spectrum_plot = pg.PlotWidget()
        _style_plot(self.spectrum_plot, "Wavelength (um)", "Energy (%)")
        self.spectrum_plot.addLegend(offset=(12, 12))
        plot_layout.addWidget(self.spectrum_plot)
        splitter.addWidget(plot_card)

        table_card = QFrame()
        table_card.setObjectName("Card")
        table_layout = QVBoxLayout(table_card)
        table_layout.setContentsMargins(12, 10, 12, 10)
        table_layout.setSpacing(6)

        self.stack_title = QLabel()
        self.stack_title.setObjectName("SectionTitle")
        table_layout.addWidget(self.stack_title)

        self.film_table = QTableWidget(0, 4)
        _configure_table(self.film_table)
        table_layout.addWidget(self.film_table)

        self.opt_summary = QLabel()
        self.opt_summary.setObjectName("MetricBanner")
        self.opt_summary.setVisible(False)
        table_layout.addWidget(self.opt_summary)

        splitter.addWidget(table_card)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        layout.addWidget(splitter, stretch=1)

        self.tabs.addTab(page, "")

    def build_analysis_tab(self) -> None:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.setSpacing(10)

        controls_card = QFrame()
        controls_card.setObjectName("Card")
        controls = QHBoxLayout(controls_card)
        controls.setContentsMargins(12, 10, 12, 10)
        controls.setSpacing(8)

        self.derivative_button = QPushButton()
        self.derivative_button.clicked.connect(self.calculate_derivatives)

        self.mc_button = QPushButton()
        self.mc_button.setObjectName("PrimaryButton")
        self.mc_button.clicked.connect(self.run_mc)

        self.sigma_label = QLabel()
        self.attempts_label = QLabel()

        controls.addWidget(self.derivative_button)
        controls.addWidget(self.mc_button)
        controls.addSpacing(10)
        controls.addWidget(self.sigma_label)
        controls.addWidget(self.sigma)
        controls.addWidget(self.attempts_label)
        controls.addWidget(self.attempts)
        controls.addStretch()
        layout.addWidget(controls_card)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        deriv_card = QFrame()
        deriv_card.setObjectName("Card")
        deriv_layout = QVBoxLayout(deriv_card)
        deriv_layout.setContentsMargins(12, 10, 12, 10)
        self.deriv_title = QLabel()
        self.deriv_title.setObjectName("SectionTitle")
        deriv_layout.addWidget(self.deriv_title)
        self.analysis_output = QTableWidget(0, 3)
        _configure_table(self.analysis_output)
        deriv_layout.addWidget(self.analysis_output)
        splitter.addWidget(deriv_card)

        mc_card = QFrame()
        mc_card.setObjectName("Card")
        mc_layout = QVBoxLayout(mc_card)
        mc_layout.setContentsMargins(12, 10, 12, 10)
        self.mc_title = QLabel()
        self.mc_title.setObjectName("SectionTitle")
        mc_layout.addWidget(self.mc_title)
        self.mc_plot = pg.PlotWidget()
        _style_plot(self.mc_plot, "Wavelength (um)", "Reflectance (%)")
        self.mc_plot.addLegend(offset=(12, 12))
        mc_layout.addWidget(self.mc_plot)
        splitter.addWidget(mc_card)

        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 3)
        layout.addWidget(splitter, stretch=1)

        self.result = QLabel()
        self.result.setObjectName("MetricBanner")
        layout.addWidget(self.result)

        self.tabs.addTab(page, "")

    def change_language(self) -> None:
        self.lang = self.language.currentData() or "en"
        is_ru = self.lang == "ru"

        self.setWindowTitle(tr(self.lang, "app_title"))
        self.header_title.setText(tr(self.lang, "app_title"))
        self.header_subtitle.setText(
            "Моделирование, анализ чувствительности и оптимизация многослойных оптических покрытий"
            if is_ru
            else "Transfer-matrix simulation, sensitivity analysis & optimization of thin-film coatings"
        )
        self.language_label.setText(tr(self.lang, "lang_label"))
        self.tabs.setTabText(0, tr(self.lang, "tab_materials"))
        self.tabs.setTabText(1, tr(self.lang, "tab_spectrum"))
        self.tabs.setTabText(2, tr(self.lang, "tab_stability"))

        self.builtin_yaml_button.setText(
            "Встроенная база YAML" if is_ru else "Built-in YAML DB"
        )
        self.yaml_material_button.setText(
            "Загрузить YAML..." if is_ru else "Load YAML..."
        )
        self.material_button.setText(tr(self.lang, "btn_load_mat"))
        self.material_search.setPlaceholderText(
            "Поиск материала..." if is_ru else "Filter materials..."
        )

        self.project_button.setText(tr(self.lang, "btn_load_dan"))
        self.calculate_button.setText(
            "Рассчитать R/T" if is_ru else "Calculate R/T"
        )
        self.optimize_button.setText(tr(self.lang, "btn_optimize"))
        self.export_csv_button.setText(
            "Экспорт CSV..." if is_ru else "Export CSV..."
        )
        self.target_label.setText(tr(self.lang, "target_label"))
        self.goal_label.setText(tr(self.lang, "goal_label"))
        self.stack_title.setText(
            "Конструкция покрытия (от внешней среды к подложке)"
            if is_ru
            else "Coating Layer Stack (Ambient -> Substrate)"
        )

        self.derivative_button.setText(
            "Рассчитать производные" if is_ru else "Calculate Derivatives"
        )
        self.mc_button.setText(tr(self.lang, "btn_run_mc"))
        self.sigma_label.setText(tr(self.lang, "sigma_label"))
        self.attempts_label.setText(tr(self.lang, "attempts_label"))
        self.deriv_title.setText(
            "Производные функции качества Q"
            if is_ru
            else "Quality Function Derivatives"
        )
        self.mc_title.setText(
            "Коридор устойчивости (Monte Carlo)"
            if is_ru
            else "Monte Carlo Stability Envelope"
        )

        self.material_table.setHorizontalHeaderLabels(
            [
                tr(self.lang, "col_name"),
                tr(self.lang, "col_const_n"),
                tr(self.lang, "col_const_k"),
                tr(self.lang, "col_points"),
            ]
        )
        self.film_table.setHorizontalHeaderLabels(
            [
                tr(self.lang, "col_name"),
                tr(self.lang, "col_geom_d"),
                tr(self.lang, "col_opt_d"),
                tr(self.lang, "col_qw"),
            ]
        )
        self.analysis_output.setHorizontalHeaderLabels(
            [
                tr(self.lang, "col_layer"),
                tr(self.lang, "col_d1"),
                tr(self.lang, "col_d2"),
            ]
        )

        self._update_materials_badge()
        if not self.status.text():
            self.status.setText(tr(self.lang, "status_ready"))

    def _update_materials_badge(self) -> None:
        count = len(self.materials)
        if self.lang == "ru":
            self.materials_badge.setText(f"Материалов в базе: {count}")
        else:
            self.materials_badge.setText(f"Loaded materials: {count}")

    def _refresh_material_table(self) -> None:
        query = (
            self.material_search.text().strip().casefold()
            if hasattr(self, "material_search")
            else ""
        )
        items = [
            mat
            for name, mat in sorted(self.materials.items(), key=lambda x: x[0].casefold())
            if not query or query in name.casefold()
        ]
        self.material_table.setRowCount(len(items))
        for row_idx, mat in enumerate(items):
            rec = mat.record
            cells = [
                rec.name,
                f"{rec.const_n:.5g}",
                f"{rec.const_k:.5g}",
                str(len(rec.table)),
            ]
            for col_idx, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if col_idx > 0:
                    item.setTextAlignment(
                        Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                    )
                self.material_table.setItem(row_idx, col_idx, item)
        self._update_materials_badge()

    def load_builtin_yaml(self) -> None:
        default_yaml = self._default_yaml_path()
        if default_yaml is None:
            self.show_error("Default legacy-materials.yaml was not found.")
            return
        try:
            records = load_legacy_materials_yaml(default_yaml)
            self.materials = {r.name: OpticalMaterial(r) for r in records}
            self._refresh_material_table()
            self.status.setText(
                f"Loaded {len(self.materials)} materials from {default_yaml.name}"
            )
        except (OSError, ValueError) as exc:
            self.show_error(exc)

    def load_materials(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Material.dat", "", "Material.dat (*.dat);;All files (*)"
        )
        if not path:
            return
        try:
            records = load_material_dat(Path(path))
            self.materials = {r.name: OpticalMaterial(r) for r in records}
            self._refresh_material_table()
            self.status.setText(f"Loaded {len(self.materials)} materials")
        except (OSError, ValueError) as exc:
            self.show_error(exc)

    def load_yaml_materials(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "YAML materials", "", "YAML (*.yaml *.yml);;All files (*)"
        )
        if not path:
            return
        try:
            records = load_legacy_materials_yaml(Path(path))
            self.materials = {r.name: OpticalMaterial(r) for r in records}
            self._refresh_material_table()
            self.status.setText(f"Loaded {len(self.materials)} materials")
        except (OSError, ValueError) as exc:
            self.show_error(exc)

    def load_project(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "FilmMgr project", "", "DAN project (*.dan);;All files (*)"
        )
        if not path:
            return
        try:
            self.project = parse_dan(Path(path), self.materials)
            if self.project.warnings:
                self.dan_warning_banner.setText("Warning: " + " | ".join(self.project.warnings))
                self.dan_warning_banner.setVisible(True)
            else:
                self.dan_warning_banner.setVisible(False)
            self.opt_summary.setVisible(False)
            self.calculate_spectrum()
            self.status.setText(
                f"Project: {Path(path).name} ({len(self.project.layers)} layers, lambda0={self.project.lambda_main} um)"
            )
        except (OSError, ValueError, KeyError) as exc:
            self.show_error(exc)

    def require_project(self) -> DanProject:
        if self.project is None:
            raise ValueError("Load a .dan project first")
        return self.project

    def current_target(self) -> QualityTarget:
        return self.target.currentData()

    def _plot_reper_points(self, project: DanProject) -> None:
        reper_sec = project.sections.get("Reper", {})
        if not reper_sec:
            return
        xs: list[float] = []
        ys: list[float] = []
        for k, v in reper_sec.items():
            if k.endswith("_Weight"):
                continue
            try:
                coord = float(k.replace(",", "."))
                val = float(v.replace(",", "."))
                wl = 10000.0 / coord if project.lambdamkm == 0 else coord
                xs.append(wl)
                ys.append(val)
            except ValueError:
                continue
        if xs:
            scatter = pg.ScatterPlotItem(
                x=xs,
                y=ys,
                size=7,
                pen=pg.mkPen("#D97706", width=1.2),
                brush=pg.mkBrush(245, 158, 11, 160),
                name="Target [Reper]",
            )
            self.spectrum_plot.addItem(scatter)

    def calculate_spectrum(self) -> None:
        try:
            project = self.require_project()
            spectrum = compute_dan_spectrum(project, self.materials)
            self.last_spectrum = spectrum

            self.spectrum_plot.clear()
            self.spectrum_plot.addLegend(offset=(12, 12))

            order = np.argsort(spectrum.wavelengths_um)
            wl_sorted = spectrum.wavelengths_um[order]
            r_sorted = spectrum.reflectance_pct[order]
            t_sorted = spectrum.transmittance_pct[order]

            self.spectrum_plot.plot(
                wl_sorted,
                r_sorted,
                pen=pg.mkPen("#2563EB", width=2.4),
                antialias=True,
                name="R (%)",
            )
            self.spectrum_plot.plot(
                wl_sorted,
                t_sorted,
                pen=pg.mkPen("#059669", width=2.4),
                antialias=True,
                name="T (%)",
            )
            self._plot_reper_points(project)

            rows = build_films_table(project, self.materials)
            self.film_table.setRowCount(len(rows))
            bold_font = QFont()
            bold_font.setBold(True)

            for i, row in enumerate(rows):
                is_boundary = i == 0 or i == len(rows) - 1
                values = [
                    row.material_label,
                    "" if row.geometric_thickness_um is None else f"{row.geometric_thickness_um:.5f}",
                    "" if row.optical_thickness_um is None else f"{row.optical_thickness_um:.5f}",
                    "" if row.optical_thickness_qw is None else f"{row.optical_thickness_qw:.4f}",
                ]
                for j, text in enumerate(values):
                    item = QTableWidgetItem(text)
                    if j > 0:
                        item.setTextAlignment(
                            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                        )
                    if is_boundary:
                        item.setFont(bold_font)
                        item.setBackground(QColor("#EEF2FF"))
                    self.film_table.setItem(i, j, item)

            self.status.setText(
                f"Spectrum calculated ({len(wl_sorted)} points, R avg={r_sorted.mean():.2f}%, T avg={t_sorted.mean():.2f}%)"
            )
        except (OSError, ValueError, KeyError) as exc:
            self.show_error(exc)

    def export_spectrum_csv(self) -> None:
        try:
            if self.last_spectrum is None:
                self.calculate_spectrum()
            if self.last_spectrum is None:
                return
            path, _ = QFileDialog.getSaveFileName(
                self, "Export Spectrum CSV", "spectrum.csv", "CSV files (*.csv)"
            )
            if not path:
                return
            spec = self.last_spectrum
            with Path(path).open("w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(["wavelength_um", "wavenumber_cm1", "R_pct", "T_pct", "A_pct"])
                for wl, r_val, t_val in zip(
                    spec.wavelengths_um, spec.reflectance_pct, spec.transmittance_pct
                ):
                    nu = 10000.0 / float(wl)
                    abs_val = max(0.0, 100.0 - float(r_val) - float(t_val))
                    writer.writerow([f"{wl:.6f}", f"{nu:.3f}", f"{r_val:.4f}", f"{t_val:.4f}", f"{abs_val:.4f}"])
            self.status.setText(f"Exported CSV: {Path(path).name}")
        except (OSError, ValueError, KeyError) as exc:
            self.show_error(exc)

    def optimize(self) -> None:
        try:
            result = optimize_thicknesses(
                self.require_project(),
                self.materials,
                target=self.current_target(),
                goal_percent=self.goal.value(),
            )
            summary = (
                f"Optimization Q: {result.initial_quality:.5g} -> "
                f"{result.final_quality:.5g} | "
                f"iterations: {result.iterations} | "
                f"success: {result.success}"
            )
            self.opt_summary.setText(summary)
            self.opt_summary.setVisible(True)
            self.result.setText(summary)
            self.status.setText(summary)
        except (OSError, ValueError, KeyError) as exc:
            self.show_error(exc)

    def calculate_derivatives(self) -> None:
        try:
            result = compute_quality_derivatives(
                self.require_project(),
                self.materials,
                target=self.current_target(),
                goal_percent=self.goal.value(),
            )
            self.analysis_output.setRowCount(len(result.first_derivatives))
            for i, (first, second) in enumerate(
                zip(result.first_derivatives, result.second_derivatives)
            ):
                for j, text in enumerate((str(i + 1), f"{first:.6g}", f"{second:.6g}")):
                    item = QTableWidgetItem(text)
                    item.setTextAlignment(
                        Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                    )
                    self.analysis_output.setItem(i, j, item)
            self.result.setText(
                f"Q0 = {result.q0:.5g}  |  "
                f"Non-optimality = {result.local_nonoptimality:.5g}  |  "
                f"Stability index = {result.stability_index:.5g}"
            )
        except (OSError, ValueError, KeyError) as exc:
            self.show_error(exc)

    def run_mc(self) -> None:
        try:
            result = run_monte_carlo(
                self.require_project(),
                self.materials,
                sigma_um=self.sigma.value(),
                attempts=self.attempts.value(),
                target=self.current_target(),
                goal_percent=self.goal.value(),
                seed=42,
            )
            self.mc_plot.clear()
            self.mc_plot.addLegend(offset=(12, 12))

            order = np.argsort(result.wavelengths_um)
            wl_sorted = result.wavelengths_um[order]
            r_mean = result.r_mean_pct[order]
            r_min = result.r_min_pct[order]
            r_max = result.r_max_pct[order]

            min_curve = self.mc_plot.plot(
                wl_sorted,
                r_min,
                pen=pg.mkPen("#93C5FD", width=1.4, style=Qt.PenStyle.DashLine),
                antialias=True,
                name="Min R (%)",
            )
            max_curve = self.mc_plot.plot(
                wl_sorted,
                r_max,
                pen=pg.mkPen("#60A5FA", width=1.4, style=Qt.PenStyle.DashLine),
                antialias=True,
                name="Max R (%)",
            )
            fill = pg.FillBetweenItem(
                min_curve, max_curve, brush=pg.mkBrush(59, 130, 246, 45)
            )
            self.mc_plot.addItem(fill)

            self.mc_plot.plot(
                wl_sorted,
                r_mean,
                pen=pg.mkPen("#1D4ED8", width=2.4),
                antialias=True,
                name="Mean R (%)",
            )
            self.result.setText(
                f"Monte Carlo: mean Q = {result.q_mean:.5g}  |  "
                f"std = {result.q_std:.5g}  |  "
                f"range = [{result.q_min:.5g}, {result.q_max:.5g}]"
            )
        except (OSError, ValueError, KeyError) as exc:
            self.show_error(exc)

    def show_error(self, error: object) -> None:
        QMessageBox.critical(self, "Film Optics Analyzer", str(error))


def main() -> int:
    app = QApplication(sys.argv)
    window = FilmOpticsWindow()
    window.resize(1180, 840)
    window.show()
    return app.exec()



if __name__ == "__main__":
    raise SystemExit(main())
