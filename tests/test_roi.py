from __future__ import annotations

import numpy as np
import pytest

from calcium_flim_imager.export import trace_records
from calcium_flim_imager.roi import extract_roi_traces, extract_traces, roi_mask


def test_extract_roi_trace_from_polygon() -> None:
    base = np.arange(16, dtype=float).reshape(4, 4)
    stack = np.stack([base, base + 100.0, base + 200.0], axis=0)
    roi = np.array(
        [
            [1.0, 1.0],
            [1.0, 3.0],
            [3.0, 3.0],
            [3.0, 1.0],
        ]
    )

    traces = extract_roi_traces(stack, [roi], frame_interval_ms=20.0)

    assert len(traces) == 1
    trace = traces[0]
    np.testing.assert_array_equal(trace.frame, np.array([0, 1, 2]))
    np.testing.assert_allclose(trace.time_s, np.array([0.0, 0.02, 0.04]))
    np.testing.assert_allclose(trace.mean_intensity, np.array([7.5, 107.5, 207.5]))


def test_extract_traces_from_mask_with_first_n_baseline() -> None:
    stack = np.zeros((4, 3, 3), dtype=float)
    stack[:, 0, 0] = np.array([10.0, 12.0, 14.0, 16.0])
    stack[:, 0, 1] = np.array([20.0, 22.0, 24.0, 26.0])
    mask = np.zeros((3, 3), dtype=bool)
    mask[0, 0] = True
    mask[0, 1] = True

    traces = extract_traces(
        stack,
        [mask],
        frame_interval_ms=50.0,
        f0_method="first_n",
        f0_n_frames=2,
    )

    assert list(traces.columns) == ["frame", "time_s", "roi_id", "mean_intensity", "area_pixels", "dff"]
    np.testing.assert_array_equal(traces["frame"].to_numpy(), np.array([0, 1, 2, 3]))
    np.testing.assert_allclose(traces["time_s"].to_numpy(), np.array([0.0, 0.05, 0.10, 0.15]))
    np.testing.assert_array_equal(traces["roi_id"].to_numpy(), np.array([1, 1, 1, 1]))
    np.testing.assert_allclose(traces["mean_intensity"].to_numpy(), np.array([15.0, 17.0, 19.0, 21.0]))
    np.testing.assert_array_equal(traces["area_pixels"].to_numpy(), np.array([2, 2, 2, 2]))
    np.testing.assert_allclose(traces["dff"].to_numpy(), np.array([-1.0 / 16.0, 1.0 / 16.0, 3.0 / 16.0, 5.0 / 16.0]))


def test_extract_traces_from_polygon_coordinates() -> None:
    base = np.arange(16, dtype=float).reshape(4, 4)
    stack = np.stack([base, base + 100.0, base + 200.0], axis=0)
    polygon = [
        [1.0, 1.0],
        [1.0, 3.0],
        [3.0, 3.0],
        [3.0, 1.0],
    ]

    traces = extract_traces(stack, polygon, f0_method="first_n", f0_n_frames=1)

    np.testing.assert_allclose(traces["mean_intensity"].to_numpy(), np.array([7.5, 107.5, 207.5]))
    np.testing.assert_array_equal(traces["area_pixels"].to_numpy(), np.array([4, 4, 4]))
    np.testing.assert_allclose(traces["dff"].to_numpy(), np.array([0.0, 100.0 / 7.5, 200.0 / 7.5]))


def test_extract_traces_returns_one_trace_per_roi() -> None:
    stack = np.array(
        [
            [[1.0, 2.0], [3.0, 4.0]],
            [[5.0, 6.0], [7.0, 8.0]],
        ]
    )
    masks = np.array(
        [
            [[True, True], [False, False]],
            [[False, False], [True, True]],
        ]
    )

    traces = extract_traces(stack, masks, f0_method="first_n", f0_n_frames=1)

    assert traces["roi_id"].tolist() == [1, 1, 2, 2]
    np.testing.assert_allclose(traces["mean_intensity"].to_numpy(), np.array([1.5, 5.5, 3.5, 7.5]))
    np.testing.assert_allclose(traces["dff"].to_numpy(), np.array([0.0, 4.0 / 1.5, 0.0, 4.0 / 3.5]))


def test_extract_traces_with_background_and_percentile_baseline() -> None:
    stack = np.zeros((3, 3, 3), dtype=float)
    stack[:, 1, 1] = np.array([10.0, 12.0, 16.0])
    stack[:, 1, 2] = np.array([14.0, 16.0, 20.0])
    stack[:, 0, 0] = np.array([2.0, 4.0, 6.0])

    roi = np.zeros((3, 3), dtype=bool)
    roi[1, 1] = True
    roi[1, 2] = True
    background = np.zeros((3, 3), dtype=bool)
    background[0, 0] = True

    traces = extract_traces(stack, {"cell_1": roi}, background_roi=background)

    assert list(traces.columns) == [
        "frame",
        "time_s",
        "roi_id",
        "mean_intensity",
        "area_pixels",
        "background_mean",
        "background_corrected_mean",
        "dff",
    ]
    assert traces["roi_id"].tolist() == ["cell_1", "cell_1", "cell_1"]
    np.testing.assert_allclose(traces["mean_intensity"].to_numpy(), np.array([12.0, 14.0, 18.0]))
    np.testing.assert_allclose(traces["background_mean"].to_numpy(), np.array([2.0, 4.0, 6.0]))
    np.testing.assert_allclose(traces["background_corrected_mean"].to_numpy(), np.array([10.0, 10.0, 12.0]))
    np.testing.assert_allclose(traces["dff"].to_numpy(), np.array([0.0, 0.0, 0.2]))


def test_trace_records_are_tidy_rows() -> None:
    stack = np.ones((2, 3, 3), dtype=float)
    roi = np.array(
        [
            [0.0, 0.0],
            [0.0, 2.0],
            [2.0, 2.0],
            [2.0, 0.0],
        ]
    )

    traces = extract_roi_traces(stack, [roi], frame_interval_ms=50.0)
    records = trace_records(traces)

    assert records == [
        {"time_s": 0.0, "roi_id": 1, "frame": 0, "mean_intensity": 1.0},
        {"time_s": 0.05, "roi_id": 1, "frame": 1, "mean_intensity": 1.0},
    ]


def test_ellipse_mask_uses_pixels_inside_bounding_box() -> None:
    vertices = np.array(
        [
            [1.0, 1.0],
            [1.0, 5.0],
            [5.0, 5.0],
            [5.0, 1.0],
        ]
    )

    mask = roi_mask(vertices, (6, 6), shape_type="ellipse")

    assert mask[2, 2]
    assert mask[3, 3]
    assert not mask[0, 0]


def test_extract_rejects_empty_roi() -> None:
    stack = np.ones((2, 4, 4), dtype=float)
    roi = np.array(
        [
            [10.0, 10.0],
            [10.0, 11.0],
            [11.0, 11.0],
            [11.0, 10.0],
        ]
    )

    with pytest.raises(ValueError, match="does not contain any pixels"):
        extract_roi_traces(stack, [roi])
