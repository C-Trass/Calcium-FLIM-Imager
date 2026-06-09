from __future__ import annotations

import numpy as np

from calcium_flim_imager.roi_labels import roi_label_data, roi_label_position, roi_label_strings


def test_roi_label_strings_numbers_rois_in_input_order() -> None:
    rois = [object(), object(), object()]

    labels = roi_label_strings(rois)

    assert labels == ["ROI 1", "ROI 2", "ROI 3"]


def test_roi_label_data_numbers_rois_in_input_order() -> None:
    rois = [
        np.array([[0.0, 0.0], [0.0, 4.0], [4.0, 4.0], [4.0, 0.0]]),
        np.array([[10.0, 2.0], [10.0, 6.0], [14.0, 6.0], [14.0, 2.0]]),
    ]

    positions, labels = roi_label_data(rois)

    assert labels == ["ROI 1", "ROI 2"]
    np.testing.assert_allclose(positions, np.array([[2.0, 2.0], [12.0, 4.0]]))


def test_roi_label_position_uses_last_two_columns_for_time_aware_coordinates() -> None:
    roi = np.array(
        [
            [5.0, 1.0, 2.0],
            [5.0, 1.0, 6.0],
            [5.0, 3.0, 6.0],
            [5.0, 3.0, 2.0],
        ]
    )

    position = roi_label_position(roi)

    np.testing.assert_allclose(position, np.array([2.0, 4.0]))


def test_roi_label_position_supports_boolean_masks() -> None:
    mask = np.zeros((5, 6), dtype=bool)
    mask[1:4, 2:6] = True

    position = roi_label_position(mask)

    np.testing.assert_allclose(position, np.array([2.0, 3.5]))


def test_roi_label_data_skips_empty_rois() -> None:
    positions, labels = roi_label_data([np.empty((0, 2))])

    assert labels == []
    assert positions.shape == (0, 2)
