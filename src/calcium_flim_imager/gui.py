"""Napari dock widget for loading stacks and extracting ROI traces."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from calcium_flim_imager.backends import resolve_backend
from calcium_flim_imager.export import (
    export_average_repeat_curve_csv,
    export_beat_rate_summary_csv,
    export_repeat_traces_csv,
    export_trace_dataframe_csv,
)
from calcium_flim_imager.flim.derived_loader import FLIM_SIGNAL_COLUMNS, load_roi_lifetime_traces_csv
from calcium_flim_imager.loading import load_image
from calcium_flim_imager.perf import performance_enabled, set_performance_logging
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
from calcium_flim_imager.roi_creation import centered_rectangle_rois
from calcium_flim_imager.roi_labels import roi_label_data, roi_label_strings
from calcium_flim_imager.thresholding import component_rectangles, make_projection, threshold_image

try:
    from napari.qt.threading import thread_worker
except Exception:  # pragma: no cover - only used when napari is unavailable
    thread_worker = None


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
        self.roi_label_layer = None
        self._roi_label_source_layer = None
        self.background_roi_layer = None
        self.current_projection: np.ndarray | None = None
        self.current_threshold_mask: np.ndarray | None = None
        self.trace_dataframe = None
        self.repeat_dataframe = None
        self.average_repeat_dataframe = None
        self.events_dataframe = None
        self.beat_rate_summary_dataframe = None
        self.current_plot_column: str | None = None
        self._workers = []
        self._busy_count = 0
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

        self.load_flim_traces_button = QPushButton("Load derived FLIM trace CSV")
        self.load_flim_traces_button.clicked.connect(self._choose_flim_trace_csv)
        layout.addWidget(self.load_flim_traces_button)

        performance_row = QHBoxLayout()
        self.performance_logging = QCheckBox("Performance logging")
        self.performance_logging.setChecked(performance_enabled())
        self.performance_logging.toggled.connect(set_performance_logging)
        performance_row.addWidget(self.performance_logging)
        self.lazy_tiff_folders = QCheckBox("Lazy TIFF folders")
        self.lazy_tiff_folders.setToolTip("Uses optional Dask lazy loading for TIFF folders when Dask is installed.")
        performance_row.addWidget(self.lazy_tiff_folders)
        layout.addLayout(performance_row)

        backend_row = QHBoxLayout()
        backend_row.addWidget(QLabel("Backend"))
        self.backend_selector = QComboBox()
        self.backend_selector.addItem("Auto (NumPy)", "auto")
        self.backend_selector.addItem("NumPy", "numpy")
        self.backend_selector.addItem("CuPy GPU (experimental)", "cupy")
        backend_row.addWidget(self.backend_selector)
        layout.addLayout(backend_row)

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

        component_count_row = QHBoxLayout()
        component_count_label = QLabel("Number of ROIs to create")
        component_count_label.setWordWrap(True)
        component_count_row.addWidget(component_count_label)
        self.component_roi_count = QSpinBox()
        self.component_roi_count.setRange(1, 1_000_000)
        self.component_roi_count.setValue(1)
        component_count_row.addWidget(self.component_roi_count)
        layout.addLayout(component_count_row)

        roi_size_row = QHBoxLayout()
        roi_size_row.addWidget(QLabel("ROI width"))
        self.manual_roi_width = QSpinBox()
        self.manual_roi_width.setRange(1, 1_000_000)
        self.manual_roi_width.setValue(50)
        self.manual_roi_width.setSuffix(" px")
        roi_size_row.addWidget(self.manual_roi_width)
        roi_size_row.addWidget(QLabel("height"))
        self.manual_roi_height = QSpinBox()
        self.manual_roi_height.setRange(1, 1_000_000)
        self.manual_roi_height.setValue(50)
        self.manual_roi_height.setSuffix(" px")
        roi_size_row.addWidget(self.manual_roi_height)
        layout.addLayout(roi_size_row)

        self.replace_existing_rois = QCheckBox("Replace existing ROIs")
        self.replace_existing_rois.setChecked(True)
        layout.addWidget(self.replace_existing_rois)

        self.create_manual_rois_button = QPushButton("Create movable ROIs")
        self.create_manual_rois_button.clicked.connect(self._create_manual_rois)
        layout.addWidget(self.create_manual_rois_button)

        self.clear_rois_button = QPushButton("Clear ROIs")
        self.clear_rois_button.clicked.connect(self._clear_rois)
        layout.addWidget(self.clear_rois_button)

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
        self.analysis_signal.addItem("Mean lifetime", "tau_mean_ns")
        self.analysis_signal.addItem("Fast lifetime", "tau_fast_ns")
        self.analysis_signal.addItem("Slow lifetime", "tau_slow_ns")
        self.analysis_signal.addItem("Slow fraction", "f_slow")
        self.analysis_signal.addItem("Photon count", "photon_count")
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
        self.plot_metric.addItem("Mean lifetime", "tau_mean_ns")
        self.plot_metric.addItem("Fast lifetime", "tau_fast_ns")
        self.plot_metric.addItem("Slow lifetime", "tau_slow_ns")
        self.plot_metric.addItem("Slow fraction", "f_slow")
        self.plot_metric.addItem("Photon count", "photon_count")
        self.plot_metric.currentIndexChanged.connect(self._refresh_plot_from_selection)
        plot_row.addWidget(self.plot_metric)
        layout.addLayout(plot_row)

        downsample_row = QHBoxLayout()
        self.downsample_plot_display = QCheckBox("Downsample display")
        self.downsample_plot_display.setChecked(True)
        downsample_row.addWidget(self.downsample_plot_display)
        self.plot_max_points = QSpinBox()
        self.plot_max_points.setRange(100, 10_000_000)
        self.plot_max_points.setValue(5000)
        self.plot_max_points.setSuffix(" points")
        downsample_row.addWidget(self.plot_max_points)
        layout.addLayout(downsample_row)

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
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)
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

    def _choose_flim_trace_csv(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load derived FLIM trace CSV",
            "",
            "CSV files (*.csv);;All files (*)",
        )
        if path:
            self._load_flim_trace_csv(Path(path))

    def _load_flim_trace_csv(self, path: Path) -> None:
        def load_task():
            return load_roi_lifetime_traces_csv(path)

        self._run_background(
            f"Loading {path.name}",
            load_task,
            lambda result: self._flim_traces_ready(path, result),
            error_title="Could not load derived FLIM trace CSV",
        )

    def _flim_traces_ready(self, path: Path, result) -> None:
        try:
            traces, metadata = result
        except Exception as exc:
            self._show_error("Could not load derived FLIM trace CSV", exc)
            return

        self.trace_dataframe = traces
        self.image_metadata = metadata
        self._clear_repeat_analysis_results()
        self.current_plot_column = None
        self._set_first_available_metric(FLIM_SIGNAL_COLUMNS)
        self._plot_traces(show_message=False)
        available = ", ".join(metadata["available_signal_columns"])
        self.status_label.setText(
            f"Loaded derived FLIM traces from {path.name}: "
            f"{metadata['n_rois']} ROI(s), {metadata['n_rows']} row(s). "
            f"Available signals: {available}."
        )

    def _load_path(self, path: Path) -> None:
        lazy = self.lazy_tiff_folders.isChecked()

        def load_task():
            return load_image(path, lazy=lazy)

        self._run_background(
            f"Loading {path.name}",
            load_task,
            lambda result: self._apply_loaded_image(path, result),
            error_title="Could not load image stack",
        )

    def _apply_loaded_image(self, path: Path, result) -> None:
        try:
            stack, metadata = result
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
        lazy_text = " lazily" if metadata.get("lazy") else ""
        fallback_text = f" {metadata['lazy_fallback']}" if metadata.get("lazy_fallback") else ""
        self.status_label.setText(
            f"Loaded {path.name}{lazy_text} with {metadata['loader_type']}: "
            f"{stack.shape[0]} frames, {stack.shape[1]} x {stack.shape[2]} pixels."
            f"{fallback_text}"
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
        if self.image_stack is None:
            self._show_message("Load an image stack before using threshold tools.")
            return

        if self.current_projection is not None:
            self._display_projection(self.current_projection)
            return

        mode = self.projection_mode.currentData()
        frame_index = self.projection_frame.value()
        backend = self._backend_for_operation()

        def projection_task():
            return make_projection(
                self.image_stack,
                mode=mode,
                frame_index=frame_index,
                backend=backend,
            )

        self._run_background(
            f"Creating {self.projection_mode.currentText().lower()}",
            projection_task,
            self._projection_ready,
            error_title="Could not create projection",
        )

    def _projection_ready(self, projection: np.ndarray) -> None:
        self.current_projection = projection
        self._display_projection(projection)

    def _display_projection(self, projection: np.ndarray) -> None:
        if not self._layer_is_present(self.projection_layer):
            self.projection_layer = self.viewer.add_image(projection, name="Threshold projection")
        else:
            self.projection_layer.data = projection
            self.projection_layer.visible = True

        self._update_threshold_value_label()
        self.status_label.setText(f"Showing {self.projection_mode.currentText().lower()}.")

    def _preview_threshold_mask(self) -> None:
        if self.image_stack is None:
            self._show_message("Load an image stack before using threshold tools.")
            return

        method = self.threshold_method.currentData()
        mode = self.projection_mode.currentData()
        frame_index = self.projection_frame.value()
        slider_fraction = self.manual_threshold_slider.value() / self.manual_threshold_slider.maximum()
        backend = self._backend_for_operation()
        existing_projection = self.current_projection

        def threshold_task():
            projection = existing_projection
            if projection is None:
                projection = make_projection(
                    self.image_stack,
                    mode=mode,
                    frame_index=frame_index,
                    backend=backend,
                )
            manual_value = _manual_threshold_value_for_projection(projection, slider_fraction)
            mask, threshold_value = threshold_image(
                projection,
                method=method,
                manual_value=manual_value,
                backend=backend,
            )
            return projection, mask, threshold_value

        self._run_background(
            "Creating threshold mask",
            threshold_task,
            self._threshold_mask_ready,
            error_title="Could not create threshold mask",
        )

    def _threshold_mask_ready(self, result) -> None:
        projection, mask, threshold_value = result
        self.current_projection = projection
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
                max_components=self.component_roi_count.value(),
            )
        except Exception as exc:
            self._show_error("Could not create ROIs from mask", exc)
            return

        if not rectangles:
            self._show_message("No connected components met the experimental ROI minimum area.")
            return

        self._ensure_roi_layer()
        if self.replace_existing_rois.isChecked():
            self._clear_roi_layer_data()
        for rectangle in rectangles:
            self.roi_layer.add(rectangle, shape_type="rectangle")
        self._update_roi_labels()
        self.viewer.layers.selection.active = self.roi_layer
        self.status_label.setText(
            f"Experimental: created {len(rectangles)} rectangular ROI(s) from the threshold mask."
        )

    def _create_manual_rois(self) -> None:
        if self.image_stack is None:
            self._show_message("Load an image stack before creating manual ROIs.")
            return

        try:
            rectangles = centered_rectangle_rois(
                self.image_stack.shape[1:],
                n_rois=self.component_roi_count.value(),
                width_px=self.manual_roi_width.value(),
                height_px=self.manual_roi_height.value(),
            )
        except Exception as exc:
            self._show_error("Could not create manual ROIs", exc)
            return

        self._ensure_roi_layer()
        if self.replace_existing_rois.isChecked():
            self._clear_roi_layer_data()
        for rectangle in rectangles:
            self.roi_layer.add(rectangle, shape_type="rectangle")
        self._update_roi_labels()
        self.viewer.layers.selection.active = self.roi_layer
        self.status_label.setText(
            f"Created {len(rectangles)} movable ROI(s). Drag or resize them in the ROIs layer."
        )

    def _clear_rois(self) -> None:
        self._ensure_roi_layer()
        self._clear_roi_layer_data()
        self._update_roi_labels()
        self.trace_dataframe = None
        self._clear_repeat_analysis_results()
        self.current_plot_column = None
        self._clear_plot("No ROI traces extracted.")
        self.viewer.layers.selection.active = self.roi_layer
        self.status_label.setText("Cleared all ROIs.")

    def _clear_roi_layer_data(self) -> None:
        if not self._layer_is_present(self.roi_layer):
            return

        self.roi_layer.data = []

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
                    backend=self._backend_for_operation(),
                )
            except Exception as exc:
                self._show_error("Could not create projection", exc)
                return None

        return self.current_projection

    def _manual_threshold_value(self, projection: np.ndarray) -> float:
        fraction = self.manual_threshold_slider.value() / self.manual_threshold_slider.maximum()
        return _manual_threshold_value_for_projection(projection, fraction)

    def _update_threshold_value_label(self) -> None:
        if self.image_stack is None:
            self.threshold_value_label.setText("Threshold value: n/a")
            return

        if self.current_projection is None:
            self.threshold_value_label.setText("Threshold value: preview needed")
            return

        value = self._manual_threshold_value(self.current_projection)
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
            self._connect_roi_label_updates()
            self._update_roi_labels()
            return

        self.roi_layer = self.viewer.add_shapes(
            name="ROIs",
            ndim=2,
            edge_color="yellow",
            face_color=[1.0, 1.0, 0.0, 0.2],
        )
        self._connect_roi_label_updates()
        self._update_roi_labels()

    def _connect_roi_label_updates(self) -> None:
        if self.roi_layer is None or self._roi_label_source_layer is self.roi_layer:
            return

        self.roi_layer.events.data.connect(self._update_roi_labels)
        self._roi_label_source_layer = self.roi_layer

    def _update_roi_labels(self, *_args) -> None:
        if not self._layer_is_present(self.roi_layer):
            self._hide_roi_labels()
            return

        labels = roi_label_strings(self.roi_layer.data)
        if not labels:
            self._clear_roi_shape_text()
            self._hide_roi_labels()
            return

        text_style = {
            "string": "{roi_label}",
            "size": 18,
            "color": "cyan",
        }
        if self._set_roi_shape_text(labels, text_style):
            self._hide_roi_labels()
            return

        label_positions, point_labels = roi_label_data(self.roi_layer.data)
        if len(point_labels) == 0:
            self._hide_roi_labels()
            return

        features = {"roi_label": point_labels}

        if not self._layer_is_present(self.roi_label_layer):
            self.roi_label_layer = self.viewer.add_points(
                label_positions,
                name="ROI labels",
                ndim=2,
                size=2,
                face_color=[1.0, 1.0, 1.0, 0.0],
                border_color=[1.0, 1.0, 1.0, 0.0],
                border_width=0,
                features=features,
                text=text_style,
            )
        else:
            self.roi_label_layer.data = label_positions
            self.roi_label_layer.features = features
            self.roi_label_layer.text = text_style
            self.roi_label_layer.visible = True

    def _set_roi_shape_text(self, labels: list[str], text_style: dict) -> bool:
        if not self._layer_is_present(self.roi_layer):
            return False

        features = {"roi_label": labels}
        try:
            self.roi_layer.features = features
        except Exception:
            try:
                self.roi_layer.properties = features
            except Exception:
                return False

        try:
            self.roi_layer.text = text_style
        except Exception:
            return False

        refresh = getattr(self.roi_layer, "refresh", None)
        if callable(refresh):
            refresh()
        return True

    def _clear_roi_shape_text(self) -> None:
        if not self._layer_is_present(self.roi_layer):
            return

        try:
            self.roi_layer.features = {"roi_label": []}
        except Exception:
            try:
                self.roi_layer.properties = {"roi_label": []}
            except Exception:
                pass

    def _hide_roi_labels(self) -> None:
        if not self._layer_is_present(self.roi_label_layer):
            return

        self.roi_label_layer.data = np.empty((0, 2), dtype=float)
        self.roi_label_layer.features = {"roi_label": []}
        self.roi_label_layer.visible = False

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
            background_roi = np.asarray(self.background_roi_layer.data[0]).copy()
            background_shape_type = str(self.background_roi_layer.shape_type[0])

        rois = [np.asarray(roi).copy() for roi in self.roi_layer.data]
        shape_types = [str(shape_type) for shape_type in self.roi_layer.shape_type]
        frame_interval_ms = self.frame_interval_ms.value()
        backend = self._backend_for_operation()

        def extract_task():
            return extract_traces(
                self.image_stack,
                rois,
                frame_interval_ms=frame_interval_ms,
                shape_types=shape_types,
                background_roi=background_roi,
                background_shape_type=background_shape_type,
                backend=backend,
            )

        self._run_background(
            "Extracting ROI traces",
            extract_task,
            self._roi_traces_ready,
            error_title="Could not extract ROI traces",
        )

    def _roi_traces_ready(self, trace_dataframe) -> None:
        self.trace_dataframe = trace_dataframe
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

        trace_dataframe = self.trace_dataframe
        window_s = self.repeat_window_s.value()

        def repeat_task():
            repeat_dataframe = chunk_trace_windows(
                trace_dataframe,
                window_s=window_s,
                signal_column=signal_column,
            )
            average_repeat_dataframe = average_repeats(repeat_dataframe)
            return repeat_dataframe, average_repeat_dataframe

        self._run_background(
            "Creating repeat average",
            repeat_task,
            self._repeat_average_ready,
            error_title="Could not create repeat average",
        )

    def _repeat_average_ready(self, result) -> None:
        self.repeat_dataframe, self.average_repeat_dataframe = result

        if self.repeat_dataframe.empty or self.average_repeat_dataframe.empty:
            self._show_message("No complete repeat windows were found for the selected window size.")
            return

        try:
            plot_repeat_average_with_overlay(
                self.repeat_dataframe,
                self.average_repeat_dataframe,
                shading="sem",
                ax=self.plot_axes,
                max_points=self._plot_max_points(),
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

        trace_dataframe = self.trace_dataframe

        def peak_task():
            events_dataframe = detect_calcium_events(
                trace_dataframe,
                signal_column=signal_column,
            )
            beat_rate_summary_dataframe = summarise_beat_rate(events_dataframe)
            return events_dataframe, beat_rate_summary_dataframe

        self._run_background(
            "Detecting peaks / beat rate",
            peak_task,
            lambda result: self._peak_detection_ready(result, signal_column),
            error_title="Could not detect peaks / beat rate",
        )

    def _peak_detection_ready(self, result, signal_column: str) -> None:
        self.events_dataframe, self.beat_rate_summary_dataframe = result

        if self.beat_rate_summary_dataframe.empty:
            self._show_message("Insufficient peaks detected.")
            return

        try:
            plot_detected_events(
                self.trace_dataframe,
                self.events_dataframe,
                signal_column=signal_column,
                ax=self.plot_axes,
                max_points=self._plot_max_points(),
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
            self._set_or_show_message("Extract ROI traces or load a derived FLIM trace CSV before plotting.", show_message)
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
            plot_trace_dataframe(
                self.trace_dataframe,
                y_column=y_column,
                ax=self.plot_axes,
                max_points=self._plot_max_points(),
            )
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
            self._show_message("Extract ROI traces or load a derived FLIM trace CSV before exporting.")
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
            self._show_message("Extract ROI traces or load a derived FLIM trace CSV before running repeat or beat-rate analysis.")
            return None

        signal_column = self.analysis_signal.currentData()
        if signal_column not in self.trace_dataframe.columns:
            self._show_message(f"Selected signal column is missing: {signal_column}")
            return None
        return str(signal_column)

    def _set_first_available_metric(self, preferred_columns) -> None:
        if self.trace_dataframe is None:
            return

        preferred_columns = list(preferred_columns)
        for combo_box in (self.plot_metric, self.analysis_signal):
            for column in preferred_columns:
                if column not in self.trace_dataframe.columns:
                    continue
                index = combo_box.findData(column)
                if index >= 0:
                    combo_box.setCurrentIndex(index)
                    break

    def _clear_repeat_analysis_results(self) -> None:
        self.repeat_dataframe = None
        self.average_repeat_dataframe = None
        self.events_dataframe = None
        self.beat_rate_summary_dataframe = None

    def _plot_max_points(self) -> int | None:
        if not self.downsample_plot_display.isChecked():
            return None
        return int(self.plot_max_points.value())

    def _backend_for_operation(self) -> str:
        requested = str(self.backend_selector.currentData())
        warnings: list[str] = []
        resolved = resolve_backend(requested, warn=warnings.append)
        if warnings:
            QMessageBox.warning(self, "Calcium FLIM Imager", warnings[0])
        return resolved.name

    def _run_background(self, label: str, function, on_return, *, error_title: str) -> None:
        if thread_worker is None:
            self._start_busy(label)
            try:
                result = function()
            except Exception as exc:
                self._finish_busy()
                self._show_error(error_title, exc)
                return
            self._finish_busy()
            on_return(result)
            return

        self._start_busy(label)
        worker = thread_worker(function)()
        self._workers.append(worker)

        def handle_return(result):
            self._finish_busy()
            on_return(result)

        def handle_error(error):
            self._finish_busy()
            self._show_error(error_title, _worker_error_to_exception(error))

        def handle_finished():
            if worker in self._workers:
                self._workers.remove(worker)

        worker.returned.connect(handle_return)
        worker.errored.connect(handle_error)
        worker.finished.connect(handle_finished)
        worker.start()

    def _start_busy(self, label: str) -> None:
        self._busy_count += 1
        self.progress_bar.setVisible(True)
        self.status_label.setText(f"{label}...")

    def _finish_busy(self) -> None:
        self._busy_count = max(0, self._busy_count - 1)
        if self._busy_count == 0:
            self.progress_bar.setVisible(False)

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


def _manual_threshold_value_for_projection(projection: np.ndarray, fraction: float) -> float:
    finite_values = projection[np.isfinite(projection)]
    if finite_values.size == 0:
        return 0.0

    min_value = float(finite_values.min())
    max_value = float(finite_values.max())
    if np.isclose(min_value, max_value):
        return min_value

    return min_value + float(fraction) * (max_value - min_value)


def _worker_error_to_exception(error) -> Exception:
    if isinstance(error, Exception):
        return error
    if isinstance(error, tuple) and len(error) >= 2 and isinstance(error[1], Exception):
        return error[1]
    return RuntimeError(str(error))
