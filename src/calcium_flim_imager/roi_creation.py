"""Helpers for creating editable ROI shapes."""

from __future__ import annotations

import math

import numpy as np


def centered_rectangle_rois(
    image_shape: tuple[int, int],
    *,
    n_rois: int = 1,
    width_px: float = 50.0,
    height_px: float = 50.0,
) -> list[np.ndarray]:
    """Create editable rectangle ROIs arranged near the image centre."""
    if n_rois <= 0:
        raise ValueError("n_rois must be positive")
    if width_px <= 0:
        raise ValueError("width_px must be positive")
    if height_px <= 0:
        raise ValueError("height_px must be positive")

    image_height, image_width = image_shape
    if image_height <= 0 or image_width <= 0:
        raise ValueError("image_shape must contain positive dimensions")

    columns = max(1, math.ceil(math.sqrt(n_rois)))
    rows = max(1, math.ceil(n_rois / columns))
    spacing_x = min(float(image_width), width_px * 1.35)
    spacing_y = min(float(image_height), height_px * 1.35)
    center_y = image_height / 2.0
    center_x = image_width / 2.0
    start_y = center_y - ((rows - 1) * spacing_y) / 2.0
    start_x = center_x - ((columns - 1) * spacing_x) / 2.0

    rectangles: list[np.ndarray] = []
    for index in range(n_rois):
        row = index // columns
        column = index % columns
        rectangle_center_y = start_y + row * spacing_y
        rectangle_center_x = start_x + column * spacing_x
        rectangles.append(
            rectangle_vertices(
                image_shape,
                center_y=rectangle_center_y,
                center_x=rectangle_center_x,
                width_px=width_px,
                height_px=height_px,
            )
        )

    return rectangles


def rectangle_vertices(
    image_shape: tuple[int, int],
    *,
    center_y: float,
    center_x: float,
    width_px: float,
    height_px: float,
) -> np.ndarray:
    """Return napari rectangle vertices clipped to image bounds."""
    image_height, image_width = image_shape
    clipped_width = min(float(width_px), float(image_width))
    clipped_height = min(float(height_px), float(image_height))
    y0 = float(np.clip(center_y - clipped_height / 2.0, 0.0, image_height - clipped_height))
    x0 = float(np.clip(center_x - clipped_width / 2.0, 0.0, image_width - clipped_width))
    y1 = y0 + clipped_height
    x1 = x0 + clipped_width
    return np.array(
        [
            [y0, x0],
            [y0, x1],
            [y1, x1],
            [y1, x0],
        ],
        dtype=float,
    )
