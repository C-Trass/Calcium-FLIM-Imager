"""Repeat-window averaging and beat-rate analysis for calcium traces."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from calcium_flim_imager.perf import time_block

REPEAT_COLUMNS = ["roi_id", "repeat_id", "repeat_time_s", "global_time_s", "frame", "signal"]
EVENT_COLUMNS = [
    "roi_id",
    "event_id",
    "peak_time_s",
    "peak_frame",
    "peak_amplitude",
    "trough_time_s",
    "trough_frame",
    "trough_amplitude",
    "inter_peak_interval_s",
    "beat_rate_bpm",
    "recording_duration_s",
    "n_detected_peaks",
    "status",
]
BEAT_RATE_COLUMNS = [
    "roi_id",
    "n_peaks",
    "mean_inter_peak_interval_s",
    "sd_inter_peak_interval_s",
    "mean_beat_rate_bpm",
    "recording_duration_s",
    "status",
]


def chunk_trace_windows(
    trace_df: pd.DataFrame,
    window_s: float = 5.0,
    signal_column: str = "dff",
    time_column: str = "time_s",
    roi_column: str = "roi_id",
    drop_partial: bool = True,
) -> pd.DataFrame:
    """Split each ROI trace into repeated fixed-duration windows."""
    with time_block("repeat window chunking"):
        _require_columns(trace_df, [signal_column, time_column, roi_column])
        if window_s <= 0:
            raise ValueError("window_s must be positive")

        records: list[dict[str, Any]] = []
        for roi_id, roi_trace in trace_df.sort_values([roi_column, time_column]).groupby(roi_column, sort=False):
            roi_trace = roi_trace.reset_index(drop=True)
            if roi_trace.empty:
                continue

            dt = _estimate_sample_interval_s(roi_trace[time_column].to_numpy(dtype=float))
            window_frames = max(1, int(round(window_s / dt)))
            sample_index = np.arange(len(roi_trace), dtype=int)
            repeat_ids = sample_index // window_frames
            repeat_frame_index = sample_index % window_frames

            if drop_partial:
                counts = pd.Series(repeat_ids).value_counts()
                complete_repeat_ids = set(int(repeat_id) for repeat_id, count in counts.items() if count == window_frames)
            else:
                complete_repeat_ids = set(int(repeat_id) for repeat_id in np.unique(repeat_ids))

            frame_values = (
                roi_trace["frame"].to_numpy()
                if "frame" in roi_trace.columns
                else sample_index
            )

            for row_index, repeat_id, frame_in_repeat in zip(
                sample_index,
                repeat_ids,
                repeat_frame_index,
                strict=True,
            ):
                repeat_id = int(repeat_id)
                if repeat_id not in complete_repeat_ids:
                    continue

                records.append(
                    {
                        "roi_id": roi_id,
                        "repeat_id": repeat_id,
                        "repeat_time_s": float(frame_in_repeat * dt),
                        "global_time_s": float(roi_trace.loc[row_index, time_column]),
                        "frame": int(frame_values[row_index]),
                        "signal": float(roi_trace.loc[row_index, signal_column]),
                    }
                )

        return pd.DataFrame.from_records(records, columns=REPEAT_COLUMNS)


def average_repeats(
    repeat_df: pd.DataFrame,
    signal_column: str = "signal",
    group_columns: tuple = ("roi_id", "repeat_time_s"),
) -> pd.DataFrame:
    """Average repeated calcium windows by ROI and repeat time."""
    with time_block("repeat averaging"):
        _require_columns(repeat_df, [signal_column, *group_columns])

        summary = (
            repeat_df.groupby(list(group_columns), sort=True)[signal_column]
            .agg(mean_signal="mean", sd_signal="std", n_repeats="count")
            .reset_index()
        )
        summary["sd_signal"] = summary["sd_signal"].fillna(0.0)
        summary["sem_signal"] = summary["sd_signal"] / np.sqrt(summary["n_repeats"])

        ordered_columns = [*group_columns, "mean_signal", "sd_signal", "sem_signal", "n_repeats"]
        return summary.loc[:, ordered_columns]


def detect_calcium_events(
    trace_df: pd.DataFrame,
    signal_column: str = "dff",
    time_column: str = "time_s",
    roi_column: str = "roi_id",
    min_peak_distance_s: float = 0.3,
    prominence: float | None = None,
    smoothing_window_frames: int = 5,
) -> pd.DataFrame:
    """Detect calcium peaks, troughs, and inter-peak intervals per ROI."""
    with time_block("peak detection"):
        _require_columns(trace_df, [signal_column, time_column, roi_column])
        if min_peak_distance_s <= 0:
            raise ValueError("min_peak_distance_s must be positive")
        if smoothing_window_frames <= 0:
            raise ValueError("smoothing_window_frames must be positive")

        records: list[dict[str, Any]] = []
        for roi_id, roi_trace in trace_df.sort_values([roi_column, time_column]).groupby(roi_column, sort=False):
            roi_trace = roi_trace.reset_index(drop=True)
            time_s = roi_trace[time_column].to_numpy(dtype=float)
            signal = roi_trace[signal_column].to_numpy(dtype=float)
            frame = roi_trace["frame"].to_numpy() if "frame" in roi_trace.columns else np.arange(len(roi_trace))

            if len(roi_trace) < 3:
                records.append(_insufficient_peak_record(roi_id, time_s))
                continue

            smoothed = _smooth_signal(signal, smoothing_window_frames)
            dt = _estimate_sample_interval_s(time_s)
            min_distance_frames = max(1, int(round(min_peak_distance_s / dt)))
            peak_indices, _peak_props = find_peaks(
                smoothed,
                distance=min_distance_frames,
                prominence=prominence,
            )
            trough_indices, _trough_props = find_peaks(
                -smoothed,
                distance=min_distance_frames,
                prominence=prominence,
            )

            if peak_indices.size < 2:
                records.append(_insufficient_peak_record(roi_id, time_s, n_peaks=int(peak_indices.size)))
                continue

            inter_peak_intervals = np.diff(time_s[peak_indices])
            mean_inter_peak_interval = float(np.mean(inter_peak_intervals))
            beat_rate_bpm = 60.0 / mean_inter_peak_interval if mean_inter_peak_interval > 0 else np.nan
            recording_duration_s = _recording_duration(time_s)

            for event_id, peak_index in enumerate(peak_indices, start=1):
                trough_index = _nearest_preceding_index(trough_indices, peak_index)
                inter_peak_interval = np.nan
                if event_id > 1:
                    inter_peak_interval = float(time_s[peak_index] - time_s[peak_indices[event_id - 2]])

                records.append(
                    {
                        "roi_id": roi_id,
                        "event_id": event_id,
                        "peak_time_s": float(time_s[peak_index]),
                        "peak_frame": int(frame[peak_index]),
                        "peak_amplitude": float(signal[peak_index]),
                        "trough_time_s": float(time_s[trough_index]) if trough_index is not None else np.nan,
                        "trough_frame": int(frame[trough_index]) if trough_index is not None else np.nan,
                        "trough_amplitude": float(signal[trough_index]) if trough_index is not None else np.nan,
                        "inter_peak_interval_s": inter_peak_interval,
                        "beat_rate_bpm": beat_rate_bpm,
                        "recording_duration_s": recording_duration_s,
                        "n_detected_peaks": int(peak_indices.size),
                        "status": "ok",
                    }
                )

        return pd.DataFrame.from_records(records, columns=EVENT_COLUMNS)


def summarise_beat_rate(events_df: pd.DataFrame) -> pd.DataFrame:
    """Summarise detected beat rate per ROI."""
    with time_block("beat-rate summary"):
        if events_df.empty:
            return pd.DataFrame(columns=BEAT_RATE_COLUMNS)
        _require_columns(events_df, ["roi_id", "peak_time_s", "inter_peak_interval_s", "status"])

        summaries: list[dict[str, Any]] = []
        for roi_id, events in events_df.groupby("roi_id", sort=False):
            ok_events = events[events["status"] == "ok"]
            peak_times = ok_events["peak_time_s"].dropna().to_numpy(dtype=float)
            intervals = ok_events["inter_peak_interval_s"].dropna().to_numpy(dtype=float)

            if peak_times.size < 2 or intervals.size == 0:
                duration = _recording_duration_from_events(events)
                summaries.append(
                    {
                        "roi_id": roi_id,
                        "n_peaks": _n_peaks_from_events(events, peak_times),
                        "mean_inter_peak_interval_s": np.nan,
                        "sd_inter_peak_interval_s": np.nan,
                        "mean_beat_rate_bpm": np.nan,
                        "recording_duration_s": duration,
                        "status": "insufficient peaks",
                    }
                )
                continue

            mean_interval = float(np.mean(intervals))
            sd_interval = float(np.std(intervals, ddof=1)) if intervals.size > 1 else 0.0
            duration = _recording_duration_from_events(events)
            summaries.append(
                {
                    "roi_id": roi_id,
                    "n_peaks": int(peak_times.size),
                    "mean_inter_peak_interval_s": mean_interval,
                    "sd_inter_peak_interval_s": sd_interval,
                    "mean_beat_rate_bpm": 60.0 / mean_interval if mean_interval > 0 else np.nan,
                    "recording_duration_s": duration,
                    "status": "ok",
                }
            )

        return pd.DataFrame.from_records(summaries, columns=BEAT_RATE_COLUMNS)


def _require_columns(dataframe: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = [column for column in columns if column not in dataframe.columns]
    if missing:
        missing_text = ", ".join(missing)
        raise ValueError(f"Missing required column(s): {missing_text}")


def _estimate_sample_interval_s(time_s: np.ndarray) -> float:
    if time_s.size < 2:
        raise ValueError("At least two time points are required")
    diffs = np.diff(time_s)
    finite_diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
    if finite_diffs.size == 0:
        raise ValueError("Time column must contain increasing finite values")
    return float(np.median(finite_diffs))


def _smooth_signal(signal: np.ndarray, smoothing_window_frames: int) -> np.ndarray:
    if smoothing_window_frames <= 1:
        return signal
    window = min(int(smoothing_window_frames), signal.size)
    if window <= 1:
        return signal
    kernel = np.ones(window, dtype=float) / window
    return np.convolve(signal, kernel, mode="same")


def _nearest_preceding_index(indices: np.ndarray, target_index: int) -> int | None:
    preceding = indices[indices < target_index]
    if preceding.size:
        return int(preceding[-1])
    if indices.size:
        nearest = int(indices[np.argmin(np.abs(indices - target_index))])
        return nearest
    return None


def _insufficient_peak_record(roi_id, time_s: np.ndarray, *, n_peaks: int = 0) -> dict[str, Any]:
    duration = _recording_duration(time_s)
    return {
        "roi_id": roi_id,
        "event_id": np.nan,
        "peak_time_s": np.nan,
        "peak_frame": np.nan,
        "peak_amplitude": np.nan,
        "trough_time_s": np.nan,
        "trough_frame": np.nan,
        "trough_amplitude": np.nan,
        "inter_peak_interval_s": np.nan,
        "beat_rate_bpm": np.nan,
        "recording_duration_s": duration,
        "n_detected_peaks": n_peaks,
        "status": "insufficient peaks",
    }


def _recording_duration_from_events(events: pd.DataFrame) -> float:
    if "recording_duration_s" in events.columns:
        durations = events["recording_duration_s"].dropna()
        if not durations.empty:
            return float(durations.iloc[0])
    peak_times = events["peak_time_s"].dropna().to_numpy(dtype=float)
    if peak_times.size:
        return float(np.nanmax(peak_times) - np.nanmin(peak_times))
    return np.nan


def _recording_duration(time_s: np.ndarray) -> float:
    return float(np.nanmax(time_s) - np.nanmin(time_s)) if time_s.size else np.nan


def _n_peaks_from_events(events: pd.DataFrame, peak_times: np.ndarray) -> int:
    if "n_detected_peaks" in events.columns:
        counts = events["n_detected_peaks"].dropna()
        if not counts.empty:
            return int(counts.iloc[0])
    return int(peak_times.size)
