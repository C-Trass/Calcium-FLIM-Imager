from __future__ import annotations

import numpy as np
import pytest

from calcium_flim_imager.roi_creation import centered_rectangle_rois, rectangle_vertices


def test_centered_rectangle_rois_creates_requested_count_and_size() -> None:
    rectangles = centered_rectangle_rois((100, 200), n_rois=3, width_px=20, height_px=10)

    assert len(rectangles) == 3
    for rectangle in rectangles:
        np.testing.assert_allclose(rectangle[:, 0].max() - rectangle[:, 0].min(), 10.0)
        np.testing.assert_allclose(rectangle[:, 1].max() - rectangle[:, 1].min(), 20.0)


def test_rectangle_vertices_clips_to_image_bounds() -> None:
    rectangle = rectangle_vertices((10, 12), center_y=0, center_x=0, width_px=20, height_px=20)

    np.testing.assert_allclose(
        rectangle,
        np.array(
            [
                [0.0, 0.0],
                [0.0, 12.0],
                [10.0, 12.0],
                [10.0, 0.0],
            ]
        ),
    )


def test_centered_rectangle_rois_rejects_non_positive_values() -> None:
    with pytest.raises(ValueError, match="n_rois"):
        centered_rectangle_rois((10, 10), n_rois=0)
    with pytest.raises(ValueError, match="width_px"):
        centered_rectangle_rois((10, 10), width_px=0)
    with pytest.raises(ValueError, match="height_px"):
        centered_rectangle_rois((10, 10), height_px=0)
