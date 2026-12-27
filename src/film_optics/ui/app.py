from __future__ import annotations

import csv
import sys
from dataclasses import replace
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

from film_optics.analytics import capture_event, get_posthog_client, log_event
from film_optics.analysis.quality import QualityTarget
from film_optics.analysis.sensitivity import compute_quality_derivatives
from film_optics.core.spectrum import (
    SpectrumData,
    build_films_table,
    compute_dan_spectrum,
    resolve_plus_ik,
)
from film_optics.i18n import tr
from film_optics.importers.dan import DanLayer, DanProject, parse_dan
from film_optics.importers.material_dat import load_material_dat
from film_optics.importers.refractiveindex import load_refractiveindex_database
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
    padding: 6px 12px;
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
    padding: 4px 8px;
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
    padding: 6px 8px;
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
        self.baseline_spectrum: SpectrumData | None = None
        self.setStyleSheet(LIGHT_SCIENTIFIC_QSS)

        central = QWidget()
        central.setObjectName("RootCentral")
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(14, 10, 14, 10)
        root_layout.setSpacing(8)

        header_card = QFrame()
        header_card.setObjectName("TopHeader")
        header_layout = QHBoxLayout(header_card)
        header_layout.setContentsMargins(14, 8, 14, 8)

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

    def _repo_root(self) -> Path:
        return Path(__file__).resolve().parents[3]

    def _default_yaml_path(self) -> Path | None:
        candidate = self._repo_root() / "data" / "materials" / "legacy-materials.yaml"
        return candidate if candidate.is_file() else None

    def _demo_dan_path(self) -> Path | None:
        candidate = self._repo_root() / "reference-data" / "metadata" / "22.dan"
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
        layout.setSpacing(8)

        toolbar_card = QFrame()
        toolbar_card.setObjectName("Card")
        toolbar = QHBoxLayout(toolbar_card)
        toolbar.setContentsMargins(12, 8, 12, 8)
        toolbar.setSpacing(8)

        self.builtin_yaml_button = QPushButton()
        self.builtin_yaml_button.setObjectName("PrimaryButton")
        self.builtin_yaml_button.clicked.connect(self.load_builtin_yaml)

        self.ri_info_button = QPushButton()
        self.ri_info_button.clicked.connect(self.load_refractiveindex_info)

        self.yaml_material_button = QPushButton()
        self.yaml_material_button.clicked.connect(self.load_yaml_materials)

        self.material_button = QPushButton()
        self.material_button.clicked.connect(self.load_materials)

        self.material_search = QLineEdit()
        self.material_search.setClearButtonEnabled(True)
        self.material_search.setMaximumWidth(240)
        self.material_search.textChanged.connect(self._refresh_material_table)

        toolbar.addWidget(self.builtin_yaml_button)
        toolbar.addWidget(self.ri_info_button)
        toolbar.addWidget(self.yaml_material_button)
        toolbar.addWidget(self.material_button)
        toolbar.addStretch()
        toolbar.addWidget(self.material_search)
        layout.addWidget(toolbar_card)

        table_card = QFrame()
        table_card.setObjectName("Card")
        table_layout = QVBoxLayout(table_card)
        table_layout.setContentsMargins(12, 10, 12, 10)
        self.material_table = QTableWidget(0, 5)
        _configure_table(self.material_table)
        table_layout.addWidget(self.material_table)
        layout.addWidget(table_card, stretch=1)

        self.tabs.addTab(page, "")

    def build_spectrum_tab(self) -> None:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.setSpacing(8)

        controls_card = QFrame()
        controls_card.setObjectName("Card")
        controls = QHBoxLayout(controls_card)
        controls.setContentsMargins(12, 8, 12, 8)
        controls.setSpacing(8)

        self.project_button = QPushButton()
        self.project_button.clicked.connect(self.load_project)

        self.demo_project_button = QPushButton()
        self.demo_project_button.clicked.connect(self.load_demo_project)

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
        controls.addWidget(self.demo_project_button)
        controls.addWidget(self.calculate_button)
        controls.addWidget(self.optimize_button)
        controls.addWidget(self.export_csv_button)
        controls.addSpacing(8)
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
        plot_layout.setContentsMargins(12, 8, 12, 8)
        self.spectrum_plot = pg.PlotWidget()
        _style_plot(self.spectrum_plot, "Wavelength (um)", "Energy (%)")
        self.spectrum_plot.addLegend(offset=(12, 12))
        plot_layout.addWidget(self.spectrum_plot)
        splitter.addWidget(plot_card)

        table_card = QFrame()
        table_card.setObjectName("Card")
        table_layout = QVBoxLayout(table_card)
        table_layout.setContentsMargins(12, 8, 12, 8)
        table_layout.setSpacing(6)

        builder_row = QHBoxLayout()
        builder_row.setSpacing(8)
        self.stack_title = QLabel()
        self.stack_title.setObjectName("SectionTitle")

        self.layer_material_combo = QComboBox()
        self.layer_material_combo.setMinimumWidth(190)

        self.layer_qw_spin = QDoubleSpinBox()
        self.layer_qw_spin.setRange(0.01, 50.0)
        self.layer_qw_spin.setDecimals(3)
        self.layer_qw_spin.setSingleStep(0.1)
        self.layer_qw_spin.setValue(1.0)

        self.add_layer_button = QPushButton()
        self.add_layer_button.clicked.connect(self.add_layer_to_stack)

        self.remove_layer_button = QPushButton()
        self.remove_layer_button.clicked.connect(self.remove_selected_layer)

        builder_row.addWidget(self.stack_title)
        builder_row.addStretch()
        builder_row.addWidget(self.layer_material_combo)
        builder_row.addWidget(self.layer_qw_spin)
        builder_row.addWidget(self.add_layer_button)
        builder_row.addWidget(self.remove_layer_button)
        table_layout.addLayout(builder_row)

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
        layout.setSpacing(8)

        controls_card = QFrame()
        controls_card.setObjectName("Card")
        controls = QHBoxLayout(controls_card)
        controls.setContentsMargins(12, 8, 12, 8)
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
        controls.addSpacing(8)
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
        deriv_layout.setContentsMargins(12, 8, 12, 8)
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
        mc_layout.setContentsMargins(12, 8, 12, 8)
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
        self.ri_info_button.setText(
            "Импорт RefractiveIndex.INFO..." if is_ru else "Import RefractiveIndex.INFO..."
        )
        self.yaml_material_button.setText(
            "Загрузить YAML..." if is_ru else "Load YAML..."
        )
        self.material_button.setText(tr(self.lang, "btn_load_mat"))
        self.material_search.setPlaceholderText(
            "Поиск материала..." if is_ru else "Filter materials..."
        )

        self.project_button.setText(tr(self.lang, "btn_load_dan"))
        self.demo_project_button.setText(
            "Демо-проект (22.dan)" if is_ru else "Demo Project (22.dan)"
        )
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
        self.add_layer_button.setText(
            "+ Добавить слой" if is_ru else "+ Add Layer"
        )
        self.remove_layer_button.setText(
            "- Удалить слой" if is_ru else "- Remove Layer"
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
                tr(self.lang, "col_source"),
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
        sorted_names = sorted(self.materials.keys(), key=str.casefold)
        if hasattr(self, "layer_material_combo"):
            current_mat = self.layer_material_combo.currentText()
            self.layer_material_combo.clear()
            self.layer_material_combo.addItems(sorted_names)
            if current_mat in self.materials:
                self.layer_material_combo.setCurrentText(current_mat)

        items = [
            self.materials[name]
            for name in sorted_names
            if not query or query in name.casefold()
        ]
        self.material_table.setRowCount(len(items))
        for row_idx, mat in enumerate(items):
            rec = mat.record
            source_info = rec.references or rec.author or rec.source_path or "legacy"
            if len(source_info) > 64:
                source_info = source_info[:61] + "..."
            cells = [
                rec.name,
                f"{rec.const_n:.5g}",
                f"{rec.const_k:.5g}",
                str(len(rec.table)),
                source_info,
            ]
            for col_idx, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if col_idx in (1, 2, 3):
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
            capture_event(
                "materials_loaded",
                {"source": "builtin_yaml", "material_count": len(self.materials)},
            )
        except (OSError, ValueError) as exc:
            self.show_error(exc)

    def load_refractiveindex_info(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "RefractiveIndex.INFO YAML",
            "",
            "RefractiveIndex YAML (*.yml *.yaml);;All files (*)",
        )
        if not path:
            return
        try:
            records = load_refractiveindex_database(Path(path))
            for rec in records:
                self.materials[rec.name] = OpticalMaterial(rec)
            self._refresh_material_table()
            self.status.setText(
                f"Imported {len(records)} RefractiveIndex.INFO material(s) (total: {len(self.materials)})"
            )
            capture_event(
                "materials_loaded",
                {
                    "source": "refractiveindex_info",
                    "imported_count": len(records),
                    "material_count": len(self.materials),
                },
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
            capture_event(
                "materials_loaded",
                {"source": "material_dat", "material_count": len(self.materials)},
            )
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
            capture_event(
                "materials_loaded",
                {"source": "yaml_file", "material_count": len(self.materials)},
            )
        except (OSError, ValueError) as exc:
            self.show_error(exc)

    def _open_dan_path(self, dan_path: Path) -> None:
        self.project = parse_dan(dan_path, self.materials)
        self.baseline_spectrum = None
        if self.project.warnings:
            self.dan_warning_banner.setText("Warning: " + " | ".join(self.project.warnings))
            self.dan_warning_banner.setVisible(True)
        else:
            self.dan_warning_banner.setVisible(False)
        self.opt_summary.setVisible(False)
        self.calculate_spectrum()
        self.status.setText(
            f"Project: {dan_path.name} ({len(self.project.layers)} layers, lambda0={self.project.lambda_main} um)"
        )

    def load_project(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "FilmMgr project", "", "DAN project (*.dan);;All files (*)"
        )
        if not path:
            return
        try:
            self._open_dan_path(Path(path))
            capture_event(
                "project_loaded",
                {"source": "file", "layer_count": len(self.require_project().layers)},
            )
        except (OSError, ValueError, KeyError) as exc:
            self.show_error(exc)

    def load_demo_project(self) -> None:
        demo_path = self._demo_dan_path()
        if demo_path is None:
            self.show_error("Demo project reference-data/metadata/22.dan was not found.")
            return
        try:
            self._open_dan_path(demo_path)
            capture_event(
                "project_loaded",
                {"source": "demo", "layer_count": len(self.require_project().layers)},
            )
        except (OSError, ValueError, KeyError) as exc:
            self.show_error(exc)

    def require_project(self) -> DanProject:
        if self.project is None:
            raise ValueError("Load a .dan project or add a layer first")
        return self.project

    def current_target(self) -> QualityTarget:
        return self.target.currentData()

    def _ensure_editable_project(self) -> DanProject:
        if self.project is not None:
            return self.project
        space = "Воздух" if "Воздух" in self.materials else "1.0"
        block = "стекло" if "стекло" in self.materials else "1.52"
        self.project = DanProject(
            space=space,
            block=block,
            lambda_main=1.0,
            equivalent=0,
            optical_thickness=True,
            layers=(),
            lambda_begin=0.4,
            lambda_end=1.2,
            spectr_points=201,
            sections={},
            lambdamkm=1,
        )
        return self.project

    def add_layer_to_stack(self) -> None:
        try:
            mat_name = self.layer_material_combo.currentText().strip()
            if not mat_name:
                raise ValueError("Select a material first")
            qw_val = float(self.layer_qw_spin.value())
            project = self._ensure_editable_project()
            n_val = resolve_plus_ik(mat_name, project.lambda_main, self.materials).real
            if n_val <= 0.0:
                raise ValueError(f"Invalid refractive index for '{mat_name}'")
            phys_um = qw_val * (project.lambda_main / 4.0) / n_val
            new_layer = DanLayer(
                material=mat_name,
                raw_thickness=qw_val,
                thickness=phys_um,
            )
            self.project = replace(project, layers=project.layers + (new_layer,))
            self.baseline_spectrum = None
            self.opt_summary.setVisible(False)
            self.calculate_spectrum()
            capture_event(
                "layer_added",
                {"quarter_waves": qw_val, "layer_count": len(self.project.layers)},
            )
        except (OSError, ValueError, KeyError) as exc:
            self.show_error(exc)

    def remove_selected_layer(self) -> None:
        try:
            project = self.require_project()
            if not project.layers:
                return
            row = self.film_table.currentRow()
            # Row 0 is ambient space, last row is substrate; layers are 1..N
            if 1 <= row <= len(project.layers):
                remove_idx = row - 1
            else:
                remove_idx = len(project.layers) - 1
            updated_layers = (
                project.layers[:remove_idx] + project.layers[remove_idx + 1 :]
            )
            self.project = replace(project, layers=updated_layers)
            self.baseline_spectrum = None
            self.opt_summary.setVisible(False)
            self.calculate_spectrum()
            capture_event("layer_removed", {"layer_count": len(updated_layers)})
        except (OSError, ValueError, KeyError) as exc:
            self.show_error(exc)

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

            if self.baseline_spectrum is not None:
                base_order = np.argsort(self.baseline_spectrum.wavelengths_um)
                self.spectrum_plot.plot(
                    self.baseline_spectrum.wavelengths_um[base_order],
                    self.baseline_spectrum.reflectance_pct[base_order],
                    pen=pg.mkPen("#94A3B8", width=1.8, style=Qt.PenStyle.DashLine),
                    antialias=True,
                    name="Initial R (%)",
                )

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
            capture_event("spectrum_exported_csv", {"point_count": len(spec.wavelengths_um)})
        except (OSError, ValueError, KeyError) as exc:
            self.show_error(exc)

    def optimize(self) -> None:
        try:
            project = self.require_project()
            if self.baseline_spectrum is None:
                self.baseline_spectrum = compute_dan_spectrum(project, self.materials)
            result = optimize_thicknesses(
                project,
                self.materials,
                target=self.current_target(),
                goal_percent=self.goal.value(),
            )
            opt_layers = tuple(
                replace(layer, thickness=float(new_d))
                for layer, new_d in zip(project.layers, result.optimized_thicknesses_um)
            )
            self.project = replace(project, layers=opt_layers)
            self.calculate_spectrum()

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
            capture_event(
                "optimization_completed",
                {
                    "source": "gui",
                    "target": "R" if self.current_target() == QualityTarget.REFLECTION else "T",
                    "layer_count": len(project.layers),
                    "initial_quality": float(result.initial_quality),
                    "final_quality": float(result.final_quality),
                    "iterations": int(result.iterations),
                    "success": bool(result.success),
                },
            )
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
            capture_event(
                "derivatives_calculated",
                {
                    "target": "R" if self.current_target() == QualityTarget.REFLECTION else "T",
                    "layer_count": len(result.first_derivatives),
                    "q0": float(result.q0),
                    "stability_index": float(result.stability_index),
                },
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
            capture_event(
                "monte_carlo_completed",
                {
                    "source": "gui",
                    "target": "R" if self.current_target() == QualityTarget.REFLECTION else "T",
                    "sigma_um": float(self.sigma.value()),
                    "attempts": int(self.attempts.value()),
                    "q_mean": float(result.q_mean),
                    "q_std": float(result.q_std),
                },
            )
        except (OSError, ValueError, KeyError) as exc:
            self.show_error(exc)

    def show_error(self, error: object) -> None:
        QMessageBox.critical(self, "Film Optics Analyzer", str(error))


def main() -> int:
    get_posthog_client()
    log_event("Desktop app started")
    app = QApplication(sys.argv)
    window = FilmOpticsWindow()
    window.resize(1220, 860)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
