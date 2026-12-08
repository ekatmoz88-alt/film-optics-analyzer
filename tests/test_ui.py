from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PySide6 = pytest.importorskip("PySide6")
pg = pytest.importorskip("pyqtgraph")

from PySide6.QtWidgets import QApplication

from film_optics.ui.app import FilmOpticsWindow


def test_gui_workflow_autoload_demo_and_layer_builder():
    app = QApplication.instance() or QApplication([])
    window = FilmOpticsWindow()

    assert window.tabs.count() == 3
    assert window.lang == "en"
    assert len(window.materials) >= 90

    # 1. Load built-in demo project (22.dan) in one click
    window.load_demo_project()
    assert window.project is not None
    assert len(window.project.layers) == 6
    assert window.last_spectrum is not None
    assert len(window.last_spectrum.wavelengths_um) == 99

    # 2. Add and remove a layer via the interactive layer builder
    window.add_layer_to_stack()
    assert len(window.project.layers) == 7
    window.remove_selected_layer()
    assert len(window.project.layers) == 6

    # 3. Switch UI language to Russian
    ru_idx = window.language.findData("ru")
    assert ru_idx >= 0
    window.language.setCurrentIndex(ru_idx)
    assert window.lang == "ru"

    window.close()
    app.processEvents()
