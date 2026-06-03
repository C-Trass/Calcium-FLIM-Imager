from __future__ import annotations

import pandas as pd

from calcium_flim_imager.export import (
    AVERAGE_REPEAT_COLUMNS,
    BEAT_RATE_SUMMARY_COLUMNS,
    REPEAT_TRACE_COLUMNS,
    export_average_repeat_curve_csv,
    export_beat_rate_summary_csv,
    export_repeat_traces_csv,
)


def test_export_repeat_traces_csv_uses_expected_columns(tmp_path) -> None:
    repeat_traces = pd.DataFrame(
        {
            "roi_id": ["ROI_1", "ROI_1", "ROI_1"],
            "repeat_id": [0, 0, 1],
            "repeat_time_s": [0.0, 0.005, 0.0],
            "global_time_s": [0.0, 0.005, 5.0],
            "frame": [0, 1, 1000],
            "signal": [0.012, 0.015, 0.010],
            "internal_column": ["ignored", "ignored", "ignored"],
        }
    )

    output_path = export_repeat_traces_csv(repeat_traces, tmp_path / "repeat_traces.csv")

    exported = pd.read_csv(output_path)
    assert list(exported.columns) == REPEAT_TRACE_COLUMNS
    assert len(exported) == 3


def test_export_average_repeat_curve_csv_uses_expected_columns(tmp_path) -> None:
    average_curve = pd.DataFrame(
        {
            "roi_id": ["ROI_1", "ROI_1"],
            "repeat_time_s": [0.0, 0.005],
            "mean_signal": [0.011, 0.014],
            "sd_signal": [0.003, 0.004],
            "sem_signal": [0.001, 0.001],
            "n_repeats": [20, 20],
            "internal_column": ["ignored", "ignored"],
        }
    )

    output_path = export_average_repeat_curve_csv(average_curve, tmp_path / "average_repeat_curve.csv")

    exported = pd.read_csv(output_path)
    assert list(exported.columns) == AVERAGE_REPEAT_COLUMNS
    assert len(exported) == 2


def test_export_beat_rate_summary_csv_uses_expected_columns(tmp_path) -> None:
    beat_rate_summary = pd.DataFrame(
        {
            "roi_id": ["ROI_1"],
            "n_peaks": [198],
            "mean_inter_peak_interval_s": [0.505],
            "sd_inter_peak_interval_s": [0.018],
            "mean_beat_rate_bpm": [118.8],
            "recording_duration_s": [100.0],
            "status": ["ok"],
        }
    )

    output_path = export_beat_rate_summary_csv(beat_rate_summary, tmp_path / "beat_rate_summary.csv")

    exported = pd.read_csv(output_path)
    assert list(exported.columns) == BEAT_RATE_SUMMARY_COLUMNS
    assert "status" not in exported.columns
    assert len(exported) == 1
