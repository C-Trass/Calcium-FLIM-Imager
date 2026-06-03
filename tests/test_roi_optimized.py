from __future__ import annotations

import numpy as np
import pandas as pd

from calcium_flim_imager.roi import calculate_dff, calculate_f0, extract_traces, roi_to_mask


def test_optimized_extract_traces_matches_simple_reference_with_background() -> None:
    stack = np.arange(5 * 6 * 7, dtype=float).reshape(5, 6, 7)
    rois = [
        np.array([[1.0, 1.0], [1.0, 4.0], [4.0, 4.0], [4.0, 1.0]]),
        np.array([[2.0, 3.0], [2.0, 6.0], [5.0, 6.0], [5.0, 3.0]]),
    ]
    background = np.array([[0.0, 0.0], [0.0, 2.0], [2.0, 2.0], [2.0, 0.0]])

    optimized = extract_traces(
        stack,
        rois,
        frame_interval_ms=10.0,
        background_roi=background,
        f0_method="first_n",
        f0_n_frames=2,
        backend="numpy",
    )
    reference = _simple_reference_extract(
        stack,
        rois,
        frame_interval_ms=10.0,
        background_roi=background,
        f0_method="first_n",
        f0_n_frames=2,
    )

    pd.testing.assert_frame_equal(optimized, reference)


def _simple_reference_extract(
    stack: np.ndarray,
    rois: list[np.ndarray],
    *,
    frame_interval_ms: float,
    background_roi,
    f0_method: str,
    f0_n_frames: int,
) -> pd.DataFrame:
    frame = np.arange(stack.shape[0], dtype=int)
    time_s = frame * (frame_interval_ms / 1000.0)
    background_mask = roi_to_mask(background_roi, stack.shape[1:])
    background_mean = np.array([stack[frame_index][background_mask].mean() for frame_index in frame])

    rows = []
    for roi_index, roi in enumerate(rois, start=1):
        mask = roi_to_mask(roi, stack.shape[1:])
        mean_intensity = np.array([stack[frame_index][mask].mean() for frame_index in frame])
        corrected = mean_intensity - background_mean
        f0 = calculate_f0(corrected, method=f0_method, n_frames=f0_n_frames)
        dff = calculate_dff(corrected, f0)
        for index in range(frame.size):
            rows.append(
                {
                    "frame": int(frame[index]),
                    "time_s": float(time_s[index]),
                    "roi_id": roi_index,
                    "mean_intensity": float(mean_intensity[index]),
                    "area_pixels": int(mask.sum()),
                    "background_mean": float(background_mean[index]),
                    "background_corrected_mean": float(corrected[index]),
                    "dff": float(dff[index]),
                }
            )

    return pd.DataFrame.from_records(
        rows,
        columns=[
            "frame",
            "time_s",
            "roi_id",
            "mean_intensity",
            "area_pixels",
            "background_mean",
            "background_corrected_mean",
            "dff",
        ],
    )
