from __future__ import annotations

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

from PySide6.QtWidgets import QApplication

from film_optics.ui.app import FilmOpticsWindow


@pytest.fixture(scope="session")
def qapp() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_main_window_initializes(qapp: QApplication) -> None:
    window = FilmOpticsWindow()

    assert window.tabs.count() == 3
    assert window.language.currentData() == "en"
    assert window.materials == {}
    assert window.project is None

    window.close()
