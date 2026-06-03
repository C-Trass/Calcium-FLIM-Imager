from __future__ import annotations

import numpy as np
import pandas as pd

from calcium_flim_imager.analysis.repeat_analysis import (
    average_repeats,
    chunk_trace_windows,
    detect_calcium_events,
    summarise_beat_rate,
)


def _synthetic_trace(duration_s: float = 100.0, fps: float = 200.0, roi_id: int = 1) -> pd.DataFrame:
    time_s = np.arange(0.0, duration_s, 1.0 / fps)
    signal = np.sin(2.0 * np.pi * 2.0 * time_s)
    return pd.DataFrame(
        {
            "frame": np.arange(time_s.size),
            "time_s": time_s,
            "roi_id": roi_id,
            "dff": signal,
            "mean_intensity": signal + 10.0,
        }
    )


def test_chunk_trace_windows_produces_20_repeats_for_100_seconds_at_200_fps() -> None:
    trace = _synthetic_trace(duration_s=100.0, fps=200.0)

    repeats = chunk_trace_windows(trace, window_s=5.0)

    assert repeats["repeat_id"].nunique() == 20
    assert len(repeats) == 20_000
    assert repeats["roi_id"].nunique() == 1
    assert repeats.groupby("repeat_id").size().eq(1_000).all()


def test_chunk_trace_windows_drop_partial_removes_incomplete_final_window() -> None:
    trace = _synthetic_trace(duration_s=100.5, fps=200.0)

    repeats = chunk_trace_windows(trace, window_s=5.0, drop_partial=True)

    assert repeats["repeat_id"].nunique() == 20
    assert len(repeats) == 20_000
    assert repeats["global_time_s"].max() < 100.0


def test_average_repeats_returns_expected_number_of_time_points() -> None:
    trace = _synthetic_trace(duration_s=100.0, fps=200.0)
    repeats = chunk_trace_windows(trace, window_s=5.0)

    average = average_repeats(repeats)

    assert len(average) == 1_000
    assert average["n_repeats"].eq(20).all()
    assert average["repeat_time_s"].min() == 0.0
    np.testing.assert_allclose(average["repeat_time_s"].max(), 4.995)


def test_detect_calcium_events_estimates_2_hz_trace_as_120_bpm() -> None:
    trace = _synthetic_trace(duration_s=100.0, fps=200.0)

    events = detect_calcium_events(
        trace,
        min_peak_distance_s=0.3,
        prominence=0.5,
        smoothing_window_frames=1,
    )
    summary = summarise_beat_rate(events)

    assert events["status"].eq("ok").all()
    assert summary.loc[0, "n_peaks"] >= 190
    assert summary.loc[0, "status"] == "ok"
    np.testing.assert_allclose(summary.loc[0, "mean_beat_rate_bpm"], 120.0, atol=0.5)


def test_detect_calcium_events_reports_insufficient_peaks() -> None:
    trace = _synthetic_trace(duration_s=2.0, fps=200.0)
    trace["dff"] = 0.0

    events = detect_calcium_events(trace, smoothing_window_frames=1)
    summary = summarise_beat_rate(events)

    assert events.loc[0, "status"] == "insufficient peaks"
    assert summary.loc[0, "status"] == "insufficient peaks"
    assert summary.loc[0, "n_peaks"] == 0
