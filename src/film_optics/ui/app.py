from __future__ import annotations

import sys
from pathlib import Path

import pyqtgraph as pg
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from film_optics.analysis.quality import QualityTarget
from film_optics.analysis.sensitivity import compute_quality_derivatives
from film_optics.core.spectrum import build_films_table, compute_dan_spectrum
from film_optics.i18n import tr
from film_optics.importers.dan import parse_dan
from film_optics.importers.material_dat import load_material_dat
from film_optics.importers.yaml_materials import load_legacy_materials_yaml
from film_optics.materials.optical_material import OpticalMaterial
from film_optics.optimization.local import optimize_thicknesses
from film_optics.simulation.monte_carlo import run_monte_carlo


class FilmOpticsWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.lang = "en"
        self.materials = {}
        self.project = None

        central = QWidget()
        root_layout = QVBoxLayout(central)

        language_row = QHBoxLayout()
        self.language_label = QLabel()
        self.language = QComboBox()
        self.language.addItem("English", "en")
        self.language.addItem("Русский", "ru")
        self.language.currentIndexChanged.connect(self.change_language)
        language_row.addWidget(self.language_label)
        language_row.addWidget(self.language)
        language_row.addStretch()
        root_layout.addLayout(language_row)

        self.tabs = QTabWidget()
        root_layout.addWidget(self.tabs)

        self.status = QLabel()
        root_layout.addWidget(self.status)
        self.setCentralWidget(central)
        self.target = QComboBox()
        self.target.addItem("Reflection (R)", QualityTarget.REFLECTION)
        self.target.addItem("Transmission (T)", QualityTarget.TRANSMISSION)

        self.goal = QDoubleSpinBox()
        self.goal.setRange(0, 100)
        self.goal.setValue(50)

        self.sigma = QDoubleSpinBox()
        self.sigma.setRange(0, 100)
        self.sigma.setDecimals(5)
        self.sigma.setValue(0.001)

        self.attempts = QSpinBox()
        self.attempts.setRange(1, 100000)
        self.attempts.setValue(100)

        self.build_materials_tab()
        self.build_spectrum_tab()
        self.build_analysis_tab()
        self.change_language()

    def build_materials_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        self.material_button = QPushButton()
        self.material_button.clicked.connect(self.load_materials)
        layout.addWidget(self.material_button)

        self.yaml_material_button = QPushButton()
        self.yaml_material_button.clicked.connect(self.load_yaml_materials)
        layout.addWidget(self.yaml_material_button)

        self.material_table = QTableWidget(0, 4)
        self.material_table.setHorizontalHeaderLabels(
            ["Material", "n", "k", "Table points"]
        )
        layout.addWidget(self.material_table)
        self.tabs.addTab(page, "")

    def build_spectrum_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)

        self.project_button = QPushButton()
        self.project_button.clicked.connect(self.load_project)
        layout.addWidget(self.project_button)

        controls = QHBoxLayout()
        self.calculate_button = QPushButton("Calculate R/T")
        self.calculate_button.clicked.connect(self.calculate_spectrum)
        self.optimize_button = QPushButton()
        self.optimize_button.clicked.connect(self.optimize)
        controls.addWidget(self.calculate_button)
        controls.addWidget(self.optimize_button)
        controls.addWidget(QLabel("Target:"))
        controls.addWidget(self.target)
        controls.addWidget(QLabel("Goal (%):"))
        controls.addWidget(self.goal)
        layout.addLayout(controls)

        self.spectrum_plot = pg.PlotWidget()
        self.spectrum_plot.setLabel("bottom", "Wavelength", units="um")
        self.spectrum_plot.setLabel("left", "Energy", units="%")
        self.spectrum_plot.addLegend()
        layout.addWidget(self.spectrum_plot)

        self.film_table = QTableWidget(0, 4)
        self.film_table.setHorizontalHeaderLabels(
            ["Material", "Geometric (um)", "Optical (um)", "Quarter waves"]
        )
        layout.addWidget(self.film_table)
        self.tabs.addTab(page, "")

    def build_analysis_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)

        controls = QHBoxLayout()
        self.derivative_button = QPushButton("Calculate derivatives")
        self.derivative_button.clicked.connect(self.calculate_derivatives)
        self.mc_button = QPushButton()
        self.mc_button.clicked.connect(self.run_mc)
        controls.addWidget(self.derivative_button)
        controls.addWidget(self.mc_button)
        controls.addWidget(QLabel("Sigma (um):"))
        controls.addWidget(self.sigma)
        controls.addWidget(QLabel("Attempts:"))
        controls.addWidget(self.attempts)
        layout.addLayout(controls)

        self.analysis_output = QTableWidget(0, 3)
        self.analysis_output.setHorizontalHeaderLabels(
            ["Layer", "First derivative", "Second derivative"]
        )
        layout.addWidget(self.analysis_output)

        self.mc_plot = pg.PlotWidget()
        self.mc_plot.setLabel("bottom", "Wavelength", units="um")
        self.mc_plot.setLabel("left", "Reflectance", units="%")
        layout.addWidget(self.mc_plot)

        self.result = QLabel()
        layout.addWidget(self.result)
        self.tabs.addTab(page, "")

    def change_language(self):
        self.lang = self.language.currentData() or "en"
        self.setWindowTitle(tr(self.lang, "app_title"))
        self.language_label.setText(tr(self.lang, "lang_label"))
        self.tabs.setTabText(0, tr(self.lang, "tab_materials"))
        self.tabs.setTabText(1, tr(self.lang, "tab_spectrum"))
        self.tabs.setTabText(2, tr(self.lang, "tab_stability"))
        self.material_button.setText(tr(self.lang, "btn_load_mat"))
        self.yaml_material_button.setText(
            "Load YAML..." if self.lang == "en" else "Загрузить YAML..."
        )
        self.project_button.setText(tr(self.lang, "btn_load_dan"))
        self.optimize_button.setText(tr(self.lang, "btn_optimize"))
        self.mc_button.setText(tr(self.lang, "btn_run_mc"))

        self.material_table.setHorizontalHeaderLabels([
            tr(self.lang, "col_name"),
            tr(self.lang, "col_const_n"),
            tr(self.lang, "col_const_k"),
            tr(self.lang, "col_points"),
        ])

        self.film_table.setHorizontalHeaderLabels([
            tr(self.lang, "col_name"),
            tr(self.lang, "col_geom_d"),
            tr(self.lang, "col_opt_d"),
            tr(self.lang, "col_qw"),
        ])

        self.analysis_output.setHorizontalHeaderLabels([
            tr(self.lang, "col_layer"),
            tr(self.lang, "col_d1"),
            tr(self.lang, "col_d2"),
        ])

        self.status.setText(tr(self.lang, "status_ready"))

    def load_materials(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Material.dat", "", "Material database (*.dat);;All files (*)"
        )
        if not path:
            return
        try:
            records = load_material_dat(Path(path))
            self.materials = {r.name: OpticalMaterial(r) for r in records}
            self.material_table.setRowCount(len(records))
            for row, record in enumerate(records):
                values = [
                    record.name, record.const_n, record.const_k, len(record.table)
                ]
                for col, value in enumerate(values):
                    self.material_table.setItem(
                        row, col, QTableWidgetItem(str(value))
                    )
            self.status.setText(f"Loaded {len(records)} materials")
        except (OSError, ValueError, KeyError) as exc:
            self.show_error(exc)

    def load_yaml_materials(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "YAML materials database",
            "",
            "YAML files (*.yaml *.yml);;All files (*)",
        )
        if not path:
            return

        try:
            records = load_legacy_materials_yaml(Path(path))
            self.materials = {r.name: OpticalMaterial(r) for r in records}
            self.material_table.setRowCount(len(records))

            for row, record in enumerate(records):
                values = [
                    record.name,
                    record.const_n,
                    record.const_k,
                    len(record.table),
                ]
                for col, value in enumerate(values):
                    self.material_table.setItem(
                        row, col, QTableWidgetItem(str(value))
                    )

            self.status.setText(f"Loaded {len(records)} materials from YAML")
        except (OSError, ValueError, KeyError) as exc:
            self.show_error(exc)

    def load_project(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "FilmMgr project", "", "DAN projects (*.dan);;All files (*)"
        )
        if not path:
            return
        try:
            self.project = parse_dan(Path(path), self.materials)
            self.status.setText(
                f"Loaded {Path(path).name}: {len(self.project.layers)} layers"
            )
            self.calculate_spectrum()
        except (OSError, ValueError, KeyError) as exc:
            self.show_error(exc)

    def require_project(self):
        if self.project is None:
            raise ValueError("Load a .dan project first")
        return self.project

    def current_target(self):
        return self.target.currentData()

    def calculate_spectrum(self):
        try:
            project = self.require_project()
            spectrum = compute_dan_spectrum(project, self.materials)
            self.spectrum_plot.clear()
            self.spectrum_plot.addLegend()
            self.spectrum_plot.plot(
                spectrum.wavelengths_um, spectrum.reflectance_pct,
                pen="r", name="R (%)"
            )
            self.spectrum_plot.plot(
                spectrum.wavelengths_um, spectrum.transmittance_pct,
                pen="b", name="T (%)"
            )
            rows = build_films_table(project, self.materials)
            self.film_table.setRowCount(len(rows))
            for i, row in enumerate(rows):
                values = [
                    row.material_label,
                    row.geometric_thickness_um,
                    row.optical_thickness_um,
                    row.optical_thickness_qw,
                ]
                for j, value in enumerate(values):
                    self.film_table.setItem(
                        i, j, QTableWidgetItem(
                            "" if value is None else str(value)
                        )
                    )
            self.status.setText("Spectrum calculated")
        except (OSError, ValueError, KeyError) as exc:
            self.show_error(exc)

    def optimize(self):
        try:
            result = optimize_thicknesses(
                self.require_project(), self.materials,
                target=self.current_target(), goal_percent=self.goal.value(),
            )
            self.result.setText(
                f"Q: {result.initial_quality:.5g} → "
                f"{result.final_quality:.5g}; "
                f"iterations: {result.iterations}; "
                f"success: {result.success}"
            )
        except (OSError, ValueError, KeyError) as exc:
            self.show_error(exc)

    def calculate_derivatives(self):
        try:
            result = compute_quality_derivatives(
                self.require_project(), self.materials,
                target=self.current_target(), goal_percent=self.goal.value(),
            )
            self.analysis_output.setRowCount(len(result.first_derivatives))
            for i, (first, second) in enumerate(
                zip(result.first_derivatives, result.second_derivatives)
            ):
                for j, value in enumerate((i + 1, first, second)):
                    self.analysis_output.setItem(
                        i, j, QTableWidgetItem(str(value))
                    )
            self.result.setText(
                f"Q0={result.q0:.5g}; "
                f"non-optimality={result.local_nonoptimality:.5g}; "
                f"stability={result.stability_index:.5g}"
            )
        except (OSError, ValueError, KeyError) as exc:
            self.show_error(exc)

    def run_mc(self):
        try:
            result = run_monte_carlo(
                self.require_project(), self.materials,
                sigma_um=self.sigma.value(),
                attempts=self.attempts.value(),
                target=self.current_target(),
                goal_percent=self.goal.value(),
                seed=42,
            )
            self.mc_plot.clear()
            self.mc_plot.plot(
                result.wavelengths_um, result.r_mean_pct,
                pen="r", name="Mean R"
            )
            self.mc_plot.plot(
                result.wavelengths_um, result.r_min_pct,
                pen="b", name="Min R"
            )
            self.mc_plot.plot(
                result.wavelengths_um, result.r_max_pct,
                pen="g", name="Max R"
            )
            self.result.setText(
                f"Monte Carlo: mean Q={result.q_mean:.5g}; "
                f"std={result.q_std:.5g}; "
                f"range=[{result.q_min:.5g}, {result.q_max:.5g}]"
            )
        except (OSError, ValueError, KeyError) as exc:
            self.show_error(exc)

    def show_error(self, error):
        QMessageBox.critical(self, "Film Optics Analyzer", str(error))


def main():
    app = QApplication(sys.argv)
    window = FilmOpticsWindow()
    window.resize(1100, 800)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
