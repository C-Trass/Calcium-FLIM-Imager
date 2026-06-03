"""ROI masking and fluorescence trace extraction."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from calcium_flim_imager.backends import ArrayBackend, resolve_backend, to_numpy
from calcium_flim_imager.perf import time_block

if TYPE_CHECKING:
    import pandas as pd

SUPPORTED_SHAPE_TYPES = {"polygon", "rectangle", "ellipse"}


@dataclass(frozen=True)
class ROITrace:
    """Mean fluorescence trace for one ROI."""

    roi_id: int
    frame: np.ndarray
    time_s: np.ndarray
    mean_intensity: np.ndarray


def extract_traces(
    data,
    rois,
    frame_interval_ms: float = 20.0,
    background_roi=None,
    *,
    f0_method: str = "percentile",
    f0_n_frames: int = 10,
    f0_percentile: float = 10.0,
    shape_types=None,
    background_shape_type: str = "polygon",
    backend: str | None = None,
) -> "pd.DataFrame":
    """Extract ROI fluorescence traces into a tidy pandas DataFrame.

    Parameters
    ----------
    data:
        Image data with shape `(T, Y, X)`.
    rois:
        One ROI, a sequence of ROIs, or a mapping of `roi_id -> ROI`. Each ROI
        can be a 2D boolean/numeric mask matching `(Y, X)` or polygon
        coordinates in `(Y, X)` order.
    frame_interval_ms:
        Time between frames in milliseconds.
    background_roi:
        Optional mask or polygon ROI used for background subtraction.
    f0_method:
        Baseline method for dF/F. Use `"first_n"` or `"percentile"`.
    f0_n_frames:
        Number of initial frames used when `f0_method="first_n"`.
    f0_percentile:
        Percentile used when `f0_method="percentile"`.
    shape_types:
        Optional napari shape type or sequence/mapping of shape types for
        polygon-coordinate ROIs. Masks ignore shape type.
    background_shape_type:
        Shape type for `background_roi` if it is polygon coordinates.
    backend:
        Numerical backend. Use `"auto"` or `"numpy"` for the default CPU path,
        or `"cupy"` for optional experimental GPU acceleration.
    """
    import pandas as pd

    with time_block("ROI trace extraction total"):
        stack = _validate_stack(data)
        if frame_interval_ms <= 0:
            raise ValueError("frame_interval_ms must be positive")

        with time_block("ROI mask creation"):
            roi_definitions = _normalize_rois(rois, stack.shape[1:], shape_types=shape_types)
        if not roi_definitions:
            raise ValueError("At least one ROI is required")

        array_backend = resolve_backend(backend)
        backend_stack = _stack_for_backend(stack, array_backend)
        frame = np.arange(stack.shape[0], dtype=int)
        time_s = frame * (frame_interval_ms / 1000.0)

        background_mean = None
        if background_roi is not None:
            background_mask = roi_to_mask(background_roi, stack.shape[1:], shape_type=background_shape_type)
            _validate_non_empty_mask(background_mask, "background ROI")
            background_mean = _mean_trace_for_mask(backend_stack, background_mask, array_backend)

        columns = ["frame", "time_s", "roi_id", "mean_intensity", "area_pixels"]
        if background_mean is not None:
            columns.extend(["background_mean", "background_corrected_mean"])
        columns.append("dff")

        trace_frames = []
        with time_block("ROI mean intensity calculation"):
            for roi_id, mask in roi_definitions:
                _validate_non_empty_mask(mask, f"ROI {roi_id}")
                mean_intensity = _mean_trace_for_mask(backend_stack, mask, array_backend)
                area_pixels = int(mask.sum())

                if background_mean is None:
                    signal_for_dff = mean_intensity
                    corrected = None
                else:
                    corrected = mean_intensity - background_mean
                    signal_for_dff = corrected

                f0 = calculate_f0(
                    signal_for_dff,
                    method=f0_method,
                    n_frames=f0_n_frames,
                    percentile=f0_percentile,
                )
                dff = calculate_dff(signal_for_dff, f0)

                trace_data: dict[str, Any] = {
                    "frame": frame,
                    "time_s": time_s,
                    "roi_id": roi_id,
                    "mean_intensity": mean_intensity,
                    "area_pixels": area_pixels,
                }
                if background_mean is not None and corrected is not None:
                    trace_data["background_mean"] = background_mean
                    trace_data["background_corrected_mean"] = corrected
                trace_data["dff"] = dff
                trace_frames.append(pd.DataFrame(trace_data, columns=columns))

        if not trace_frames:
            return pd.DataFrame(columns=columns)

        return pd.concat(trace_frames, ignore_index=True).loc[:, columns]


def extract_roi_traces(
    image_stack: np.ndarray,
    rois: Sequence[np.ndarray],
    *,
    frame_interval_ms: float = 20.0,
    shape_types: Sequence[str] | None = None,
    backend: str | None = None,
) -> list[ROITrace]:
    """Extract mean fluorescence intensity per frame for each ROI.

    Parameters
    ----------
    image_stack:
        Image data with shape `(T, Y, X)`.
    rois:
        Sequence of napari-style shape vertex arrays. Coordinates are expected
        as `(Y, X)`. If extra dimensions are present, the final two columns are
        used so ROIs drawn on time-aware layers can still be processed.
    frame_interval_ms:
        Time between frames in milliseconds.
    shape_types:
        Optional napari shape types for the ROIs. Supported area shapes are
        `polygon`, `rectangle`, and `ellipse`. Missing types default to
        `polygon`.
    """
    stack = np.asarray(image_stack)
    if stack.ndim != 3:
        raise ValueError(f"Expected image_stack with shape (T, Y, X), found {stack.shape}")
    if frame_interval_ms <= 0:
        raise ValueError("frame_interval_ms must be positive")

    if shape_types is None:
        shape_types = ["polygon"] * len(rois)
    if len(shape_types) != len(rois):
        raise ValueError("shape_types must have the same length as rois")

    frame = np.arange(stack.shape[0], dtype=int)
    time_s = frame * (frame_interval_ms / 1000.0)
    array_backend = resolve_backend(backend)
    backend_stack = _stack_for_backend(stack, array_backend)

    traces: list[ROITrace] = []
    for roi_index, (vertices, shape_type) in enumerate(zip(rois, shape_types, strict=True), start=1):
        mask = roi_mask(vertices, stack.shape[1:], shape_type=str(shape_type))
        if not np.any(mask):
            raise ValueError(f"ROI {roi_index} does not contain any pixels")

        mean_intensity = _mean_trace_for_mask(backend_stack, mask, array_backend)
        traces.append(
            ROITrace(
                roi_id=roi_index,
                frame=frame.copy(),
                time_s=time_s.copy(),
                mean_intensity=mean_intensity,
            )
        )

    return traces


def roi_to_mask(roi, image_shape: tuple[int, int], *, shape_type: str = "polygon") -> np.ndarray:
    """Convert a mask or polygon-coordinate ROI into a 2D boolean mask."""
    array = np.asarray(roi)

    if array.ndim == 2 and array.shape == image_shape:
        return array.astype(bool, copy=False)

    if array.ndim == 2:
        return roi_mask(array, image_shape, shape_type=shape_type)

    raise ValueError(
        f"ROI must be a 2D mask with shape {image_shape} or polygon coordinates with shape (N, 2); "
        f"found shape {array.shape}"
    )


def roi_mask(vertices: np.ndarray, image_shape: tuple[int, int], *, shape_type: str = "polygon") -> np.ndarray:
    """Return a boolean mask for a napari Shapes ROI."""
    shape_type = shape_type.lower()
    yx_vertices = _coerce_yx_vertices(vertices)

    if shape_type == "ellipse":
        return _ellipse_mask(yx_vertices, image_shape)
    if shape_type in {"polygon", "rectangle"}:
        return _polygon_mask(yx_vertices, image_shape)

    supported = ", ".join(sorted(SUPPORTED_SHAPE_TYPES))
    raise ValueError(f"Unsupported ROI shape type '{shape_type}'. Supported shape types: {supported}")


def _coerce_yx_vertices(vertices: np.ndarray) -> np.ndarray:
    array = np.asarray(vertices, dtype=float)
    if array.ndim != 2 or array.shape[0] < 3 or array.shape[1] < 2:
        raise ValueError("ROI vertices must have shape (N, 2) or (N, D) with N >= 3")
    return array[:, -2:]


def _polygon_mask(vertices: np.ndarray, image_shape: tuple[int, int]) -> np.ndarray:
    height, width = image_shape
    y_grid, x_grid = np.mgrid[:height, :width]
    y = y_grid + 0.5
    x = x_grid + 0.5
    inside = np.zeros(image_shape, dtype=bool)

    y_vertices = vertices[:, 0]
    x_vertices = vertices[:, 1]
    j = len(vertices) - 1
    for i in range(len(vertices)):
        yi = y_vertices[i]
        xi = x_vertices[i]
        yj = y_vertices[j]
        xj = x_vertices[j]

        crosses_scanline = (yi > y) != (yj > y)
        x_intersection = (xj - xi) * (y - yi) / ((yj - yi) + np.finfo(float).eps) + xi
        inside ^= crosses_scanline & (x < x_intersection)
        j = i

    return inside


def _ellipse_mask(vertices: np.ndarray, image_shape: tuple[int, int]) -> np.ndarray:
    height, width = image_shape
    min_y, min_x = vertices.min(axis=0)
    max_y, max_x = vertices.max(axis=0)
    radius_y = (max_y - min_y) / 2.0
    radius_x = (max_x - min_x) / 2.0
    if radius_y <= 0 or radius_x <= 0:
        return np.zeros(image_shape, dtype=bool)

    center_y = (min_y + max_y) / 2.0
    center_x = (min_x + max_x) / 2.0
    y_grid, x_grid = np.mgrid[:height, :width]
    y = y_grid + 0.5
    x = x_grid + 0.5
    normalized = ((y - center_y) / radius_y) ** 2 + ((x - center_x) / radius_x) ** 2
    return normalized <= 1.0


def calculate_f0(
    trace: np.ndarray,
    *,
    method: str = "percentile",
    n_frames: int = 10,
    percentile: float = 10.0,
) -> float:
    """Calculate a baseline fluorescence value for dF/F."""
    values = np.asarray(trace, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("trace must be a non-empty 1D array")

    method = method.lower()
    if method == "first_n":
        if n_frames <= 0:
            raise ValueError("f0_n_frames must be positive")
        return float(values[:n_frames].mean())

    if method == "percentile":
        if not 0 <= percentile <= 100:
            raise ValueError("f0_percentile must be between 0 and 100")
        return float(np.percentile(values, percentile))

    raise ValueError("f0_method must be 'first_n' or 'percentile'")


def calculate_dff(trace: np.ndarray, f0: float) -> np.ndarray:
    """Calculate dF/F as `(F - F0) / F0`."""
    values = np.asarray(trace, dtype=float)
    if np.isclose(f0, 0.0):
        return np.full(values.shape, np.nan, dtype=float)
    return (values - f0) / f0


def _validate_stack(data) -> np.ndarray:
    stack = np.asarray(data)
    if stack.ndim != 3:
        raise ValueError(f"Expected data with shape (T, Y, X), found {stack.shape}")
    return stack


def _stack_for_backend(stack: np.ndarray, array_backend: ArrayBackend):
    if array_backend.is_gpu:
        return array_backend.module.asarray(stack)
    return stack


def _mean_trace_for_mask(stack, mask: np.ndarray, array_backend: ArrayBackend) -> np.ndarray:
    mask_flat = np.asarray(mask, dtype=bool).ravel()
    stack_2d = stack.reshape((stack.shape[0], -1))
    if array_backend.is_gpu:
        backend_mask = array_backend.module.asarray(mask_flat)
        return to_numpy(stack_2d[:, backend_mask].mean(axis=1), array_backend)
    return np.asarray(stack_2d[:, mask_flat].mean(axis=1))


def _normalize_rois(rois, image_shape: tuple[int, int], *, shape_types=None) -> list[tuple[Any, np.ndarray]]:
    if isinstance(rois, Mapping):
        items = list(rois.items())
        return [
            (roi_id, roi_to_mask(roi, image_shape, shape_type=_shape_type_at(shape_types, index, roi_id)))
            for index, (roi_id, roi) in enumerate(items)
        ]

    roi_array = _regular_array_or_none(rois)
    if roi_array is not None:
        if roi_array.ndim == 2:
            return [(1, roi_to_mask(roi_array, image_shape, shape_type=_shape_type_at(shape_types, 0, 1)))]
        if roi_array.ndim == 3 and roi_array.shape[1:] == image_shape:
            return [
                (index + 1, roi_to_mask(roi_array[index], image_shape))
                for index in range(roi_array.shape[0])
            ]
        if roi_array.ndim == 3 and roi_array.shape[-1] >= 2:
            return [
                (
                    index + 1,
                    roi_to_mask(
                        roi_array[index],
                        image_shape,
                        shape_type=_shape_type_at(shape_types, index, index + 1),
                    ),
                )
                for index in range(roi_array.shape[0])
            ]

    roi_list = list(rois)
    return [
        (index + 1, roi_to_mask(roi, image_shape, shape_type=_shape_type_at(shape_types, index, index + 1)))
        for index, roi in enumerate(roi_list)
    ]


def _regular_array_or_none(value) -> np.ndarray | None:
    try:
        array = np.asarray(value)
    except ValueError:
        return None
    if array.dtype == object:
        return None
    return array


def _shape_type_at(shape_types, index: int, roi_id) -> str:
    if shape_types is None:
        return "polygon"
    if isinstance(shape_types, str):
        return shape_types
    if isinstance(shape_types, Mapping):
        return str(shape_types.get(roi_id, "polygon"))
    return str(shape_types[index])


def _validate_non_empty_mask(mask: np.ndarray, name: str) -> None:
    if mask.ndim != 2:
        raise ValueError(f"{name} mask must be 2D; found shape {mask.shape}")
    if not np.any(mask):
        raise ValueError(f"{name} does not contain any pixels")
