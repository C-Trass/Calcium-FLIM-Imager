"""Helpers for displaying ROI identifiers in the napari viewer."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np


def roi_label_strings(rois: Iterable, *, prefix: str = "ROI ") -> list[str]:
    """Return display labels for ROIs in extraction order."""
    return [f"{prefix}{roi_index}" for roi_index, _roi in enumerate(list(rois), start=1)]


def roi_label_data(rois: Iterable, *, prefix: str = "ROI ") -> tuple[np.ndarray, list[str]]:
    """Return label positions and display strings for ROI definitions.

    Labels are ordered exactly like the ROI sequence, matching the IDs assigned
    during trace extraction.
    """
    roi_list = list(rois)
    positions: list[np.ndarray] = []
    display_labels = roi_label_strings(roi_list, prefix=prefix)
    visible_labels: list[str] = []

    for label, roi in zip(display_labels, roi_list, strict=True):
        position = roi_label_position(roi)
        if position is None:
            continue
        positions.append(position)
        visible_labels.append(label)

    if not positions:
        return np.empty((0, 2), dtype=float), []

    return np.vstack(positions).astype(float), visible_labels


def roi_label_position(roi) -> np.ndarray | None:
    """Return a stable ``(Y, X)`` label position for an ROI."""
    array = np.asarray(roi)
    if array.size == 0:
        return None

    if array.dtype == bool and array.ndim == 2:
        return _mask_center(array)

    if array.ndim == 2 and array.shape[1] >= 2:
        return _coordinate_center(array[:, -2:])

    if array.ndim == 2:
        return _mask_center(array.astype(bool))

    return None


def _coordinate_center(coordinates: np.ndarray) -> np.ndarray | None:
    coordinates = np.asarray(coordinates, dtype=float)
    finite_rows = np.isfinite(coordinates).all(axis=1)
    coordinates = coordinates[finite_rows]
    if coordinates.size == 0:
        return None

    y_min, x_min = np.min(coordinates, axis=0)
    y_max, x_max = np.max(coordinates, axis=0)
    return np.array([(y_min + y_max) / 2.0, (x_min + x_max) / 2.0], dtype=float)


def _mask_center(mask: np.ndarray) -> np.ndarray | None:
    y_pixels, x_pixels = np.nonzero(mask)
    if y_pixels.size == 0:
        return None

    return np.array(
        [
            (float(y_pixels.min()) + float(y_pixels.max())) / 2.0,
            (float(x_pixels.min()) + float(x_pixels.max())) / 2.0,
        ],
        dtype=float,
    )
