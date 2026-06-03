"""Application entry point for Calcium FLIM Imager."""

from __future__ import annotations

import sys


def main() -> None:
    """Launch the napari GUI."""
    from qtpy.QtWidgets import QApplication

    qt_app = QApplication.instance() or QApplication(sys.argv)

    from calcium_flim_imager.splash import create_splash_screen, finish_splash_screen

    splash = create_splash_screen()

    import napari

    from calcium_flim_imager.gui import CalciumFlimDock

    viewer = None
    try:
        viewer = napari.Viewer(title="Calcium FLIM Imager")
        dock = CalciumFlimDock(viewer)
        viewer.window.add_dock_widget(dock, name="Calcium FLIM Imager", area="right")
        qt_app.processEvents()
    finally:
        main_window = getattr(getattr(viewer, "window", None), "_qt_window", None)
        finish_splash_screen(splash, main_window)

    napari.run()


if __name__ == "__main__":
    main()
