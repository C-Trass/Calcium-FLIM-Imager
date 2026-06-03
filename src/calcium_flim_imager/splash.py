"""Qt splash screen helpers for the application launcher."""

from __future__ import annotations

from contextlib import suppress
from importlib import resources

from qtpy.QtCore import Qt
from qtpy.QtGui import QColor, QPixmap
from qtpy.QtWidgets import QApplication, QSplashScreen

SPLASH_TEXT = "Loading Calcium FLIM Imager..."


def create_splash_screen() -> QSplashScreen | None:
    """Create and show the application splash screen if the asset is available."""
    pixmap = _load_splash_pixmap()
    if pixmap is None or pixmap.isNull():
        return None

    splash = QSplashScreen(pixmap)
    splash.setWindowFlag(Qt.WindowStaysOnTopHint, True)
    splash.showMessage(
        SPLASH_TEXT,
        Qt.AlignBottom | Qt.AlignHCenter,
        QColor("white"),
    )
    splash.show()
    _process_events()
    return splash


def finish_splash_screen(splash: QSplashScreen | None, main_window=None) -> None:
    """Close the splash screen, optionally tying it to the main window."""
    if splash is None:
        return

    if main_window is not None:
        with suppress(RuntimeError):
            splash.finish(main_window)
            _process_events()
            return

    with suppress(RuntimeError):
        splash.close()
        _process_events()


def _load_splash_pixmap() -> QPixmap | None:
    with suppress(FileNotFoundError, ModuleNotFoundError, RuntimeError, OSError):
        asset = resources.files("calcium_flim_imager").joinpath("assets", "flim_splash.png")
        with resources.as_file(asset) as asset_path:
            if not asset_path.exists():
                return None
            return QPixmap(str(asset_path))
    return None


def _process_events() -> None:
    app = QApplication.instance()
    if app is not None:
        app.processEvents()
