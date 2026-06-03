"""Projection and thresholding helpers for ROI discovery previews."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from calcium_flim_imager.backends import resolve_backend, to_numpy
from calcium_flim_imager.perf import time_block

PROJECTION_MODES = {"mean", "max", "frame"}
THRESHOLD_METHODS = {"manual", "otsu"}


def make_projection(data, *, mode: str = "mean", frame_index: int = 0, backend: str | None = None) -> np.ndarray:
    """Return a 2D projection from `(T, Y, X)` image data."""
    with time_block("threshold projection"):
        stack = data if hasattr(data, "ndim") and hasattr(data, "shape") else np.asarray(data)
        if stack.ndim != 3:
            raise ValueError(f"Expected data with shape (T, Y, X), found {stack.shape}")

        mode = mode.lower()
        array_backend = resolve_backend(backend)
        backend_stack = array_backend.module.asarray(np.asarray(stack)) if array_backend.is_gpu else stack
        if mode == "mean":
            return _compute_projection_result(backend_stack.mean(axis=0), array_backend)
        if mode == "max":
            return _compute_projection_result(backend_stack.max(axis=0), array_backend)
        if mode == "frame":
            if not 0 <= frame_index < stack.shape[0]:
                raise ValueError(f"frame_index must be between 0 and {stack.shape[0] - 1}")
            return _compute_projection_result(backend_stack[frame_index], array_backend)

        supported = ", ".join(sorted(PROJECTION_MODES))
        raise ValueError(f"Unsupported projection mode '{mode}'. Supported modes: {supported}")


def manual_threshold(image, threshold: float, *, backend: str | None = None) -> np.ndarray:
    """Return a boolean mask where finite pixels are greater than `threshold`."""
    with time_block("manual threshold"):
        array = np.asarray(image)
        if array.ndim != 2:
            raise ValueError(f"Expected a 2D image for thresholding, found {array.shape}")
        array_backend = resolve_backend(backend)
        backend_array = array_backend.module.asarray(array) if array_backend.is_gpu else array
        return to_numpy(array_backend.module.isfinite(backend_array) & (backend_array > threshold), array_backend)


def otsu_threshold(image) -> float:
    """Estimate an Otsu threshold from a 2D image using unique intensity levels."""
    with time_block("Otsu threshold"):
        array = _finite_2d_values(image)
        unique_values = np.unique(array)
        if unique_values.size == 1:
            return float(unique_values[0])

        thresholds = (unique_values[:-1] + unique_values[1:]) / 2.0
        best_threshold = float(thresholds[0])
        best_score = -np.inf

        for threshold in thresholds:
            background = array[array <= threshold]
            foreground = array[array > threshold]
            if background.size == 0 or foreground.size == 0:
                continue

            weight_background = background.size / array.size
            weight_foreground = foreground.size / array.size
            score = weight_background * weight_foreground * (background.mean() - foreground.mean()) ** 2
            if score > best_score:
                best_score = float(score)
                best_threshold = float(threshold)

        return best_threshold


def threshold_image(
    image,
    *,
    method: str = "manual",
    manual_value: float | None = None,
    backend: str | None = None,
) -> tuple[np.ndarray, float]:
    """Threshold a 2D image and return `(mask, threshold_value)`."""
    with time_block("threshold mask creation"):
        method = method.lower()
        if method == "manual":
            if manual_value is None:
                raise ValueError("manual_value is required when method='manual'")
            threshold = float(manual_value)
        elif method == "otsu":
            threshold = otsu_threshold(image)
        else:
            supported = ", ".join(sorted(THRESHOLD_METHODS))
            raise ValueError(f"Unsupported threshold method '{method}'. Supported methods: {supported}")

        return manual_threshold(image, threshold, backend=backend), threshold


def connected_components(mask, *, connectivity: int = 8) -> np.ndarray:
    """Label connected components in a 2D boolean mask."""
    with time_block("connected components"):
        bool_mask = np.asarray(mask, dtype=bool)
        if bool_mask.ndim != 2:
            raise ValueError(f"Expected a 2D mask, found {bool_mask.shape}")
        if connectivity not in {4, 8}:
            raise ValueError("connectivity must be 4 or 8")

        labels = np.zeros(bool_mask.shape, dtype=np.int32)
        current_label = 0
        neighbors = _neighbor_offsets(connectivity)

        for y, x in zip(*np.nonzero(bool_mask), strict=True):
            if labels[y, x] != 0:
                continue

            current_label += 1
            labels[y, x] = current_label
            stack = [(int(y), int(x))]

            while stack:
                current_y, current_x = stack.pop()
                for offset_y, offset_x in neighbors:
                    next_y = current_y + offset_y
                    next_x = current_x + offset_x
                    if not (0 <= next_y < bool_mask.shape[0] and 0 <= next_x < bool_mask.shape[1]):
                        continue
                    if not bool_mask[next_y, next_x] or labels[next_y, next_x] != 0:
                        continue
                    labels[next_y, next_x] = current_label
                    stack.append((next_y, next_x))

        return labels


def component_rectangles(mask_or_labels, *, min_area: int = 1, max_components: int | None = None) -> list[np.ndarray]:
    """Return napari rectangle vertices for connected components."""
    with time_block("ROI rectangles from connected components"):
        if min_area <= 0:
            raise ValueError("min_area must be positive")
        if max_components is not None and max_components <= 0:
            raise ValueError("max_components must be positive when provided")

        labels = _labels_from_mask_or_labels(mask_or_labels)
        rectangles: list[np.ndarray] = []

        for label_id in _positive_labels(labels):
            ys, xs = np.nonzero(labels == label_id)
            area = ys.size
            if area < min_area:
                continue

            min_y = float(ys.min())
            max_y = float(ys.max() + 1)
            min_x = float(xs.min())
            max_x = float(xs.max() + 1)
            rectangles.append(
                np.array(
                    [
                        [min_y, min_x],
                        [min_y, max_x],
                        [max_y, max_x],
                        [max_y, min_x],
                    ],
                    dtype=float,
                )
            )
            if max_components is not None and len(rectangles) >= max_components:
                break

        return rectangles


def _finite_2d_values(image) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim != 2:
        raise ValueError(f"Expected a 2D image for thresholding, found {array.shape}")

    values = array[np.isfinite(array)].astype(float, copy=False)
    if values.size == 0:
        raise ValueError("Thresholding requires at least one finite pixel")
    return values


def _neighbor_offsets(connectivity: int) -> list[tuple[int, int]]:
    offsets = [(-1, 0), (0, -1), (0, 1), (1, 0)]
    if connectivity == 8:
        offsets.extend([(-1, -1), (-1, 1), (1, -1), (1, 1)])
    return offsets


def _labels_from_mask_or_labels(mask_or_labels) -> np.ndarray:
    array = np.asarray(mask_or_labels)
    if array.ndim != 2:
        raise ValueError(f"Expected a 2D mask or labels image, found {array.shape}")
    if array.dtype == bool or set(np.unique(array)).issubset({0, 1}):
        return connected_components(array.astype(bool, copy=False))
    return array.astype(np.int32, copy=False)


def _positive_labels(labels: np.ndarray) -> Iterable[int]:
    for label_id in np.unique(labels):
        if label_id > 0:
            yield int(label_id)


def _compute_projection_result(result, array_backend) -> np.ndarray:
    if hasattr(result, "compute"):
        result = result.compute()
    return to_numpy(result, array_backend)
