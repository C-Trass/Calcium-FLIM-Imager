"""CSV export helpers for extracted fluorescence traces."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

from calcium_flim_imager.roi import ROITrace

CSV_COLUMNS = ["time_s", "roi_id", "frame", "mean_intensity"]
REPEAT_TRACE_COLUMNS = ["roi_id", "repeat_id", "repeat_time_s", "global_time_s", "frame", "signal"]
AVERAGE_REPEAT_COLUMNS = ["roi_id", "repeat_time_s", "mean_signal", "sd_signal", "sem_signal", "n_repeats"]
BEAT_RATE_SUMMARY_COLUMNS = [
    "roi_id",
    "n_peaks",
    "mean_inter_peak_interval_s",
    "sd_inter_peak_interval_s",
    "mean_beat_rate_bpm",
    "recording_duration_s",
]


def trace_records(traces: Iterable[ROITrace]) -> list[dict[str, float | int]]:
    """Return tidy row dictionaries for a collection of ROI traces."""
    records: list[dict[str, float | int]] = []
    for trace in traces:
        for frame, time_s, mean_intensity in zip(
            trace.frame,
            trace.time_s,
            trace.mean_intensity,
            strict=True,
        ):
            records.append(
                {
                    "time_s": float(time_s),
                    "roi_id": int(trace.roi_id),
                    "frame": int(frame),
                    "mean_intensity": float(mean_intensity),
                }
            )
    return records


def export_traces_csv(traces: Iterable[ROITrace], path: str | Path) -> Path:
    """Write extracted traces to a CSV file and return the output path."""
    output_path = Path(path)
    records = trace_records(traces)

    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(records)

    return output_path


def export_trace_dataframe_csv(traces, path: str | Path) -> Path:
    """Write a trace DataFrame to CSV and return the output path."""
    output_path = Path(path)
    traces.to_csv(output_path, index=False)
    return output_path


def export_repeat_traces_csv(repeat_traces, path: str | Path) -> Path:
    """Write repeat-window traces with the public beta CSV column structure."""
    return _export_dataframe_columns(repeat_traces, path, REPEAT_TRACE_COLUMNS)


def export_average_repeat_curve_csv(average_curve, path: str | Path) -> Path:
    """Write average repeat curves with the public beta CSV column structure."""
    return _export_dataframe_columns(average_curve, path, AVERAGE_REPEAT_COLUMNS)


def export_beat_rate_summary_csv(beat_rate_summary, path: str | Path) -> Path:
    """Write beat-rate summaries with the public beta CSV column structure."""
    return _export_dataframe_columns(beat_rate_summary, path, BEAT_RATE_SUMMARY_COLUMNS)


def _export_dataframe_columns(dataframe, path: str | Path, columns: list[str]) -> Path:
    missing = [column for column in columns if column not in dataframe.columns]
    if missing:
        missing_text = ", ".join(missing)
        raise ValueError(f"Cannot export CSV because required column(s) are missing: {missing_text}")

    output_path = Path(path)
    dataframe.loc[:, columns].to_csv(output_path, index=False)
    return output_path
