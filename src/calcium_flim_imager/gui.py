"""Napari dock widget for loading stacks and extracting ROI traces."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QComboBox,
    QFileDialog,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QMenu,
    QMessageBox,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from calcium_flim_imager.export import (
    export_average_repeat_curve_csv,
    export_beat_rate_summary_csv,
    export_repeat_traces_csv,
    export_trace_dataframe_csv,
)
from calcium_flim_imager.loading import load_image
from calcium_flim_imager.analysis.repeat_analysis import (
    average_repeats,
    chunk_trace_windows,
    detect_calcium_events,
    summarise_beat_rate,
)
from calcium_flim_imager.plotting import (
    plot_column_available,
    plot_detected_events,
    plot_repeat_average_with_overlay,
    plot_trace_dataframe,
)
from calcium_flim_imager.roi import extract_traces
from calcium_flim_imager.thresholding import component_rectangles, make_projection, threshold_image


class CalciumFlimDock(QWidget):
    """Dock widget that coordinates napari layers and trace extraction."""

    def __init__(self, viewer):
        super().__init__()
        self.viewer = viewer
        self.image_stack: np.ndarray | None = None
        self.image_metadata: dict = {}
        self.image_layer = None
        self.projection_layer = None
        self.threshold_layer = None
        self.roi_layer = None
        self.background_roi_layer = None
        self.current_projection: np.ndarray | None = None
        self.current_threshold_mask: np.ndarray | None = None
        self.trace_dataframe = None
        self.repeat_dataframe = None
        self.average_repeat_dataframe = None
        self.events_dataframe = None
        self.beat_rate_summary_dataframe = None
        self.current_plot_column: str | None = None
        self.figure = Figure(figsize=(4, 3))
        self.plot_axes = self.figure.add_subplot(111)

        self._build_ui()
        self._clear_plot("No ROI traces extracted.")

    def _build_ui(self) -> None:
        layout = QVBoxLayout()
        layout.setSpacing(8)

        self.load_button = QPushButton("Load image stack")
        load_menu = QMenu(self)
        load_menu.addAction("Load TIFF/AVI file...", self._choose_image_file)
        load_menu.addAction("Load TIFF folder...", self._choose_tiff_folder)
        self.load_button.setMenu(load_menu)
        layout.addWidget(self.load_button)

        frame_row = QHBoxLayout()
        frame_row.addWidget(QLabel("Frame interval"))
        self.frame_interval_ms = QDoubleSpinBox()
        self.frame_interval_ms.setDecimals(3)
        self.frame_interval_ms.setRange(0.001, 1_000_000.0)
        self.frame_interval_ms.setValue(20.0)
        self.frame_interval_ms.setSuffix(" ms")
        frame_row.addWidget(self.frame_interval_ms)
        layout.addLayout(frame_row)

        projection_row = QHBoxLayout()
        projection_row.addWidget(QLabel("Projection"))
        self.projection_mode = QComboBox()
        self.projection_mode.addItem("Mean projection", "mean")
        self.projection_mode.addItem("Max projection", "max")
        self.projection_mode.addItem("Selected frame", "frame")
        self.projection_mode.currentIndexChanged.connect(self._projection_controls_changed)
        projection_row.addWidget(self.projection_mode)
        self.projection_frame = QSpinBox()
        self.projection_frame.setRange(0, 0)
        self.projection_frame.valueChanged.connect(self._projection_controls_changed)
        projection_row.addWidget(self.projection_frame)
        layout.addLayout(projection_row)

        self.show_projection_button = QPushButton("Show projection")
        self.show_projection_button.clicked.connect(self._show_projection)
        layout.addWidget(self.show_projection_button)

        threshold_row = QHBoxLayout()
        threshold_row.addWidget(QLabel("Threshold"))
        self.threshold_method = QComboBox()
        self.threshold_method.addItem("Manual threshold", "manual")
        self.threshold_method.addItem("Otsu threshold", "otsu")
        self.threshold_method.currentIndexChanged.connect(self._threshold_controls_changed)
        threshold_row.addWidget(self.threshold_method)
        layout.addLayout(threshold_row)

        self.manual_threshold_slider = QSlider(Qt.Horizontal)
        self.manual_threshold_slider.setRange(0, 1000)
        self.manual_threshold_slider.setValue(500)
        self.manual_threshold_slider.valueChanged.connect(self._threshold_controls_changed)
        layout.addWidget(self.manual_threshold_slider)

        self.threshold_value_label = QLabel("Threshold value: n/a")
        layout.addWidget(self.threshold_value_label)

        self.preview_threshold_button = QPushButton("Preview threshold mask")
        self.preview_threshold_button.clicked.connect(self._preview_threshold_mask)
        layout.addWidget(self.preview_threshold_button)

        component_row = QHBoxLayout()
        component_row.addWidget(QLabel("Min area"))
        self.component_min_area = QSpinBox()
        self.component_min_area.setRange(1, 1_000_000)
        self.component_min_area.setValue(5)
        component_row.addWidget(self.component_min_area)
        layout.addLayout(component_row)

        self.create_rois_button = QPushButton("Experimental: Create ROIs from mask")
        self.create_rois_button.clicked.connect(self._create_rois_from_threshold_mask)
        layout.addWidget(self.create_rois_button)

        self.extract_button = QPushButton("Extract ROI traces")
        self.extract_button.clicked.connect(self._extract_traces)
        layout.addWidget(self.extract_button)

        analysis_window_row = QHBoxLayout()
        analysis_window_row.addWidget(QLabel("Repeat window"))
        self.repeat_window_s = QDoubleSpinBox()
        self.repeat_window_s.setDecimals(3)
        self.repeat_window_s.setRange(0.001, 10_000.0)
        self.repeat_window_s.setValue(5.0)
        self.repeat_window_s.setSuffix(" s")
        analysis_window_row.addWidget(self.repeat_window_s)
        layout.addLayout(analysis_window_row)

        analysis_signal_row = QHBoxLayout()
        analysis_signal_row.addWidget(QLabel("Analyse"))
        self.analysis_signal = QComboBox()
        self.analysis_signal.addItem("Raw mean intensity", "mean_intensity")
        self.analysis_signal.addItem("Background-corrected intensity", "background_corrected_mean")
        self.analysis_signal.addItem("dF/F0", "dff")
        analysis_signal_row.addWidget(self.analysis_signal)
        layout.addLayout(analysis_signal_row)

        self.repeat_average_button = QPushButton("Create repeat average")
        self.repeat_average_button.clicked.connect(self._create_repeat_average)
        layout.addWidget(self.repeat_average_button)

        self.detect_peaks_button = QPushButton("Detect peaks / beat rate")
        self.detect_peaks_button.clicked.connect(self._detect_peaks_and_beat_rate)
        layout.addWidget(self.detect_peaks_button)

        self.export_repeats_button = QPushButton("Export repeat traces CSV")
        self.export_repeats_button.clicked.connect(self._export_repeat_traces)
        layout.addWidget(self.export_repeats_button)

        self.export_average_button = QPushButton("Export average curve CSV")
        self.export_average_button.clicked.connect(self._export_average_curve)
        layout.addWidget(self.export_average_button)

        self.export_beat_rate_button = QPushButton("Export beat-rate summary CSV")
        self.export_beat_rate_button.clicked.connect(self._export_beat_rate_summary)
        layout.addWidget(self.export_beat_rate_button)

        plot_row = QHBoxLayout()
        plot_row.addWidget(QLabel("Plot"))
        self.plot_metric = QComboBox()
        self.plot_metric.addItem("Raw mean intensity", "mean_intensity")
        self.plot_metric.addItem("Background-corrected intensity", "background_corrected_mean")
        self.plot_metric.addItem("dF/F0", "dff")
        self.plot_metric.currentIndexChanged.connect(self._refresh_plot_from_selection)
        plot_row.addWidget(self.plot_metric)
        layout.addLayout(plot_row)

        self.plot_button = QPushButton("Plot traces")
        self.plot_button.clicked.connect(self._plot_traces)
        layout.addWidget(self.plot_button)

        self.save_plot_button = QPushButton("Save Plot")
        self.save_plot_button.clicked.connect(self._save_plot)
        layout.addWidget(self.save_plot_button)

        self.plot_canvas = FigureCanvas(self.figure)
        self.plot_canvas.setMinimumHeight(240)
        layout.addWidget(self.plot_canvas)

        self.export_button = QPushButton("Export traces to CSV")
        self.export_button.clicked.connect(self._export_traces)
        layout.addWidget(self.export_button)

        self.status_label = QLabel("Load an image stack to begin.")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)
        layout.addStretch()
        self.setLayout(layout)

    def _choose_image_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load image stack",
            "",
            "Supported image stacks (*.tif *.tiff *.avi);;TIFF files (*.tif *.tiff);;AVI files (*.avi);;All files (*)",
        )
        if path:
            self._load_path(Path(path))

    def _choose_tiff_folder(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Load TIFF folder")
        if path:
            self._load_path(Path(path))

    def _load_path(self, path: Path) -> None:
        try:
            stack, metadata = load_image(path)
        except Exception as exc:
            self._show_error("Could not load image stack", exc)
            return

        self.image_stack = stack
        self.image_metadata = metadata
        self.trace_dataframe = None
        self._clear_repeat_analysis_results()
        self.current_plot_column = None
        self.current_projection = None
        self.current_threshold_mask = None
        self._clear_plot("No ROI traces extracted.")
        self._clear_threshold_layers()
        self.projection_frame.setRange(0, max(0, stack.shape[0] - 1))
        self.projection_frame.setValue(0)
        self._update_threshold_value_label()

        if not self._layer_is_present(self.image_layer):
            self.image_layer = self.viewer.add_image(stack, name="Image stack")
        else:
            self.image_layer.data = stack

        self._ensure_roi_layer()
        self._ensure_background_roi_layer()
        self.viewer.layers.selection.active = self.roi_layer
        self.status_label.setText(
            f"Loaded {path.name} with {metadata['loader_type']}: "
            f"{stack.shape[0]} frames, {stack.shape[1]} x {stack.shape[2]} pixels."
        )

    def _projection_controls_changed(self, *_args) -> None:
        self.current_projection = None
        self.current_threshold_mask = None
        if self._layer_is_present(self.threshold_layer):
            self.threshold_layer.visible = False
        self._update_threshold_value_label()

    def _threshold_controls_changed(self, *_args) -> None:
        self.current_threshold_mask = None
        if self._layer_is_present(self.threshold_layer):
            self.threshold_layer.visible = False
        self._update_threshold_value_label()

    def _show_projection(self) -> None:
        projection = self._get_current_projection(show_message=True)
        if projection is None:
            return

        if not self._layer_is_present(self.projection_layer):
            self.projection_layer = self.viewer.add_image(projection, name="Threshold projection")
        else:
            self.projection_layer.data = projection
            self.projection_layer.visible = True

        self.status_label.setText(f"Showing {self.projection_mode.currentText().lower()}.")

    def _preview_threshold_mask(self) -> None:
        projection = self._get_current_projection(show_message=True)
        if projection is None:
            return

        method = self.threshold_method.currentData()
        manual_value = self._manual_threshold_value(projection)

        try:
            mask, threshold_value = threshold_image(projection, method=method, manual_value=manual_value)
        except Exception as exc:
            self._show_error("Could not create threshold mask", exc)
            return

        self.current_threshold_mask = mask
        self.threshold_value_label.setText(f"Threshold value: {threshold_value:.6g}")

        labels = mask.astype(np.uint8)
        if not self._layer_is_present(self.threshold_layer):
            self.threshold_layer = self.viewer.add_labels(labels, name="Threshold mask", opacity=0.35)
        else:
            self.threshold_layer.data = labels
            self.threshold_layer.opacity = 0.35
            self.threshold_layer.visible = True

        self.status_label.setText(f"Previewing threshold mask with {int(mask.sum())} foreground pixel(s).")

    def _create_rois_from_threshold_mask(self) -> None:
        if self.current_threshold_mask is None:
            self._preview_threshold_mask()
        if self.current_threshold_mask is None:
            return

        try:
            rectangles = component_rectangles(
                self.current_threshold_mask,
                min_area=self.component_min_area.value(),
            )
        except Exception as exc:
            self._show_error("Could not create ROIs from mask", exc)
            return

        if not rectangles:
            self._show_message("No connected components met the experimental ROI minimum area.")
            return

        self._ensure_roi_layer()
        for rectangle in rectangles:
            self.roi_layer.add(rectangle, shape_type="rectangle")
        self.viewer.layers.selection.active = self.roi_layer
        self.status_label.setText(
            f"Experimental: created {len(rectangles)} rectangular ROI(s) from the threshold mask."
        )

    def _get_current_projection(self, *, show_message: bool) -> np.ndarray | None:
        if self.image_stack is None:
            self._set_or_show_message("Load an image stack before using threshold tools.", show_message)
            return None

        if self.current_projection is None:
            try:
                self.current_projection = make_projection(
                    self.image_stack,
                    mode=self.projection_mode.currentData(),
                    frame_index=self.projection_frame.value(),
                )
            except Exception as exc:
                self._show_error("Could not create projection", exc)
                return None

        return self.current_projection

    def _manual_threshold_value(self, projection: np.ndarray) -> float:
        finite_values = projection[np.isfinite(projection)]
        if finite_values.size == 0:
            return 0.0

        min_value = float(finite_values.min())
        max_value = float(finite_values.max())
        if np.isclose(min_value, max_value):
            return min_value

        fraction = self.manual_threshold_slider.value() / self.manual_threshold_slider.maximum()
        return min_value + fraction * (max_value - min_value)

    def _update_threshold_value_label(self) -> None:
        if self.image_stack is None:
            self.threshold_value_label.setText("Threshold value: n/a")
            return

        projection = self._get_current_projection(show_message=False)
        if projection is None:
            self.threshold_value_label.setText("Threshold value: n/a")
            return

        value = self._manual_threshold_value(projection)
        if self.threshold_method.currentData() == "manual":
            self.threshold_value_label.setText(f"Threshold value: {value:.6g}")
        else:
            self.threshold_value_label.setText("Threshold value: Otsu on preview")

    def _clear_threshold_layers(self) -> None:
        if self._layer_is_present(self.projection_layer):
            self.projection_layer.visible = False
        if self._layer_is_present(self.threshold_layer):
            self.threshold_layer.visible = False

    def _ensure_roi_layer(self) -> None:
        if self._layer_is_present(self.roi_layer):
            return

        self.roi_layer = self.viewer.add_shapes(
            name="ROIs",
            ndim=2,
            edge_color="yellow",
            face_color=[1.0, 1.0, 0.0, 0.2],
        )

    def _ensure_background_roi_layer(self) -> None:
        if self._layer_is_present(self.background_roi_layer):
            return

        self.background_roi_layer = self.viewer.add_shapes(
            name="Background ROI",
            ndim=2,
            edge_color="magenta",
            face_color=[1.0, 0.0, 1.0, 0.15],
        )

    def _layer_is_present(self, layer) -> bool:
        return layer is not None and any(existing_layer is layer for existing_layer in self.viewer.layers)

    def _extract_traces(self) -> None:
        if self.image_stack is None:
            self._show_message("Load an image stack before extracting traces.")
            return

        self._ensure_roi_layer()
        self._ensure_background_roi_layer()
        if len(self.roi_layer.data) == 0:
            self.trace_dataframe = None
            self._clear_repeat_analysis_results()
            self.current_plot_column = None
            self._clear_plot("No ROI traces extracted.")
            self._show_message("Draw at least one ROI in the ROIs Shapes layer.")
            return

        background_roi = None
        background_shape_type = "polygon"
        if len(self.background_roi_layer.data) > 0:
            background_roi = self.background_roi_layer.data[0]
            background_shape_type = str(self.background_roi_layer.shape_type[0])

        try:
            self.trace_dataframe = extract_traces(
                self.image_stack,
                self.roi_layer.data,
                frame_interval_ms=self.frame_interval_ms.value(),
                shape_types=self.roi_layer.shape_type,
                background_roi=background_roi,
                background_shape_type=background_shape_type,
            )
        except Exception as exc:
            self._show_error("Could not extract ROI traces", exc)
            return

        self._clear_repeat_analysis_results()
        if not plot_column_available(self.trace_dataframe, self.plot_metric.currentData()):
            self.plot_metric.setCurrentIndex(0)
        self._plot_traces(show_message=False)
        self.status_label.setText(
            f"Extracted {self.trace_dataframe['roi_id'].nunique()} ROI trace(s) "
            f"across {self.image_stack.shape[0]} frames."
        )

    def _create_repeat_average(self) -> None:
        signal_column = self._selected_analysis_signal()
        if signal_column is None:
            return

        try:
            self.repeat_dataframe = chunk_trace_windows(
                self.trace_dataframe,
                window_s=self.repeat_window_s.value(),
                signal_column=signal_column,
            )
            self.average_repeat_dataframe = average_repeats(self.repeat_dataframe)
        except Exception as exc:
            self._show_error("Could not create repeat average", exc)
            return

        if self.repeat_dataframe.empty or self.average_repeat_dataframe.empty:
            self._show_message("No complete repeat windows were found for the selected window size.")
            return

        try:
            plot_repeat_average_with_overlay(
                self.repeat_dataframe,
                self.average_repeat_dataframe,
                shading="sem",
                ax=self.plot_axes,
            )
        except Exception as exc:
            self._show_error("Could not plot repeat average", exc)
            return

        self.current_plot_column = "repeat_average"
        self.plot_canvas.draw_idle()
        n_repeats = int(self.repeat_dataframe["repeat_id"].nunique())
        self.status_label.setText(f"Created repeat average from {n_repeats} repeat window(s).")

    def _detect_peaks_and_beat_rate(self) -> None:
        signal_column = self._selected_analysis_signal()
        if signal_column is None:
            return

        try:
            self.events_dataframe = detect_calcium_events(
                self.trace_dataframe,
                signal_column=signal_column,
            )
            self.beat_rate_summary_dataframe = summarise_beat_rate(self.events_dataframe)
        except Exception as exc:
            self._show_error("Could not detect peaks / beat rate", exc)
            return

        if self.beat_rate_summary_dataframe.empty:
            self._show_message("Insufficient peaks detected.")
            return

        try:
            plot_detected_events(
                self.trace_dataframe,
                self.events_dataframe,
                signal_column=signal_column,
                ax=self.plot_axes,
            )
            self.current_plot_column = "detected_events"
            self.plot_canvas.draw_idle()
        except Exception as exc:
            self._show_error("Could not plot detected events", exc)
            return

        statuses = set(self.beat_rate_summary_dataframe["status"].astype(str))
        if statuses == {"insufficient peaks"}:
            self.status_label.setText("Insufficient peaks detected for beat-rate analysis.")
            return

        ok_summary = self.beat_rate_summary_dataframe[self.beat_rate_summary_dataframe["status"] == "ok"]
        mean_bpm = ok_summary["mean_beat_rate_bpm"].mean()
        self.status_label.setText(f"Detected peaks and estimated mean beat rate: {mean_bpm:.2f} bpm.")

    def _refresh_plot_from_selection(self, *_args) -> None:
        self._plot_traces(show_message=False)

    def _plot_traces(self, show_message: bool = True) -> None:
        if self.trace_dataframe is None or self.trace_dataframe.empty:
            self.current_plot_column = None
            self._clear_plot("No ROI traces extracted.")
            self._set_or_show_message("Extract ROI traces before plotting.", show_message)
            return

        y_column = self.plot_metric.currentData()
        if not plot_column_available(self.trace_dataframe, y_column):
            self.current_plot_column = None
            self._clear_plot("Plot column is not available.")
            self._set_or_show_message(
                "Background-corrected intensity is only available after drawing a Background ROI.",
                show_message,
            )
            return

        try:
            plot_trace_dataframe(self.trace_dataframe, y_column=y_column, ax=self.plot_axes)
        except Exception as exc:
            self.current_plot_column = None
            self._clear_plot("Could not plot ROI traces.")
            self._show_error("Could not plot ROI traces", exc)
            return

        self.current_plot_column = y_column
        self.plot_canvas.draw_idle()

    def _save_plot(self) -> None:
        if self.current_plot_column is None:
            self._show_message("Plot ROI traces before saving a plot.")
            return

        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save plot as PNG",
            "roi_traces.png",
            "PNG files (*.png);;All files (*)",
        )
        if not path:
            return

        try:
            self.figure.savefig(path, dpi=150)
        except Exception as exc:
            self._show_error("Could not save plot", exc)
            return

        self.status_label.setText(f"Saved plot to {path}.")

    def _export_traces(self) -> None:
        if self.trace_dataframe is None or self.trace_dataframe.empty:
            self._show_message("Extract ROI traces before exporting.")
            return

        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export traces to CSV",
            "roi_traces.csv",
            "CSV files (*.csv);;All files (*)",
        )
        if not path:
            return

        try:
            output_path = export_trace_dataframe_csv(self.trace_dataframe, path)
        except Exception as exc:
            self._show_error("Could not export traces", exc)
            return

        self.status_label.setText(f"Exported traces to {output_path}.")

    def _export_repeat_traces(self) -> None:
        if self.repeat_dataframe is None or self.repeat_dataframe.empty:
            self._show_message("Create a repeat average before exporting repeat traces.")
            return
        self._export_dataframe(
            self.repeat_dataframe,
            "Export repeat traces CSV",
            "repeat_traces.csv",
            export_repeat_traces_csv,
        )

    def _export_average_curve(self) -> None:
        if self.average_repeat_dataframe is None or self.average_repeat_dataframe.empty:
            self._show_message("Create a repeat average before exporting the average curve.")
            return
        self._export_dataframe(
            self.average_repeat_dataframe,
            "Export average curve CSV",
            "average_repeat_curve.csv",
            export_average_repeat_curve_csv,
        )

    def _export_beat_rate_summary(self) -> None:
        if self.beat_rate_summary_dataframe is None or self.beat_rate_summary_dataframe.empty:
            self._show_message("Detect peaks / beat rate before exporting the beat-rate summary.")
            return
        self._export_dataframe(
            self.beat_rate_summary_dataframe,
            "Export beat-rate summary CSV",
            "beat_rate_summary.csv",
            export_beat_rate_summary_csv,
        )

    def _export_dataframe(self, dataframe, title: str, default_name: str, export_function) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            title,
            default_name,
            "CSV files (*.csv);;All files (*)",
        )
        if not path:
            return

        try:
            output_path = export_function(dataframe, path)
        except Exception as exc:
            self._show_error("Could not export CSV", exc)
            return

        self.status_label.setText(f"Exported CSV to {output_path}.")

    def _clear_plot(self, message: str) -> None:
        self.plot_axes.clear()
        self.plot_axes.text(
            0.5,
            0.5,
            message,
            ha="center",
            va="center",
            transform=self.plot_axes.transAxes,
        )
        self.plot_axes.set_axis_off()
        self.figure.tight_layout()
        self.plot_canvas.draw_idle()

    def _selected_analysis_signal(self) -> str | None:
        if self.trace_dataframe is None or self.trace_dataframe.empty:
            self._show_message("Extract ROI traces before running repeat or beat-rate analysis.")
            return None

        signal_column = self.analysis_signal.currentData()
        if signal_column not in self.trace_dataframe.columns:
            self._show_message(f"Selected signal column is missing: {signal_column}")
            return None
        return str(signal_column)

    def _clear_repeat_analysis_results(self) -> None:
        self.repeat_dataframe = None
        self.average_repeat_dataframe = None
        self.events_dataframe = None
        self.beat_rate_summary_dataframe = None

    def _set_or_show_message(self, message: str, show_message: bool) -> None:
        if show_message:
            self._show_message(message)
        else:
            self.status_label.setText(message)

    def _show_message(self, message: str) -> None:
        self.status_label.setText(message)
        QMessageBox.information(self, "Calcium FLIM Imager", message)

    def _show_error(self, title: str, exc: Exception) -> None:
        message = f"{title}: {exc}"
        self.status_label.setText(message)
        QMessageBox.critical(self, title, str(exc))
