from __future__ import annotations

import numpy as np
import pytest

from calcium_flim_imager.thresholding import (
    component_rectangles,
    connected_components,
    make_projection,
    otsu_threshold,
    threshold_image,
)


def test_make_projection_returns_mean_max_or_frame() -> None:
    data = np.array(
        [
            [[1, 2], [3, 4]],
            [[5, 1], [7, 2]],
            [[9, 3], [1, 8]],
        ],
        dtype=np.uint16,
    )

    np.testing.assert_allclose(make_projection(data, mode="mean"), np.array([[5.0, 2.0], [11.0 / 3.0, 14.0 / 3.0]]))
    np.testing.assert_array_equal(make_projection(data, mode="max"), np.array([[9, 3], [7, 8]], dtype=np.uint16))
    np.testing.assert_array_equal(make_projection(data, mode="frame", frame_index=1), data[1])


def test_make_projection_rejects_bad_frame_index() -> None:
    data = np.zeros((2, 3, 4), dtype=np.uint8)

    with pytest.raises(ValueError, match="frame_index"):
        make_projection(data, mode="frame", frame_index=2)


def test_manual_threshold_returns_expected_mask() -> None:
    image = np.array(
        [
            [0.0, 2.0, 5.0],
            [np.nan, 6.0, 10.0],
        ]
    )

    mask, threshold = threshold_image(image, method="manual", manual_value=5.0)

    assert threshold == 5.0
    np.testing.assert_array_equal(
        mask,
        np.array(
            [
                [False, False, False],
                [False, True, True],
            ]
        ),
    )


def test_otsu_threshold_separates_two_level_image() -> None:
    image = np.array(
        [
            [0.0, 0.0, 10.0],
            [0.0, 10.0, 10.0],
        ]
    )

    threshold = otsu_threshold(image)
    mask, used_threshold = threshold_image(image, method="otsu")

    assert threshold == 5.0
    assert used_threshold == 5.0
    np.testing.assert_array_equal(
        mask,
        np.array(
            [
                [False, False, True],
                [False, True, True],
            ]
        ),
    )


def test_connected_components_labels_components() -> None:
    mask = np.array(
        [
            [True, False, False, False],
            [False, True, False, True],
            [False, False, False, True],
        ]
    )

    labels_4 = connected_components(mask, connectivity=4)
    labels_8 = connected_components(mask, connectivity=8)

    assert labels_4.max() == 3
    assert labels_8.max() == 2
    assert labels_8[0, 0] == labels_8[1, 1]
    assert labels_8[1, 3] == labels_8[2, 3]


def test_component_rectangles_returns_bounding_boxes_with_min_area() -> None:
    mask = np.array(
        [
            [True, True, False, False, False],
            [False, False, False, True, False],
            [False, False, False, True, True],
        ]
    )

    rectangles = component_rectangles(mask, min_area=2)

    assert len(rectangles) == 2
    np.testing.assert_array_equal(
        rectangles[0],
        np.array(
            [
                [0.0, 0.0],
                [0.0, 2.0],
                [1.0, 2.0],
                [1.0, 0.0],
            ]
        ),
    )
    np.testing.assert_array_equal(
        rectangles[1],
        np.array(
            [
                [1.0, 3.0],
                [1.0, 5.0],
                [3.0, 5.0],
                [3.0, 3.0],
            ]
        ),
    )


def test_component_rectangles_respects_max_components() -> None:
    mask = np.array(
        [
            [True, False, True, False],
            [False, False, False, False],
            [True, False, True, False],
        ]
    )

    rectangles = component_rectangles(mask, max_components=2)

    assert len(rectangles) == 2
    np.testing.assert_array_equal(
        rectangles[0],
        np.array(
            [
                [0.0, 0.0],
                [0.0, 1.0],
                [1.0, 1.0],
                [1.0, 0.0],
            ]
        ),
    )
    np.testing.assert_array_equal(
        rectangles[1],
        np.array(
            [
                [0.0, 2.0],
                [0.0, 3.0],
                [1.0, 3.0],
                [1.0, 2.0],
            ]
        ),
    )


def test_component_rectangles_rejects_non_positive_max_components() -> None:
    mask = np.ones((2, 2), dtype=bool)

    with pytest.raises(ValueError, match="max_components"):
        component_rectangles(mask, max_components=0)
