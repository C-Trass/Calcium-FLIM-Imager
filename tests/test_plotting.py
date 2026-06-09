from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import pandas as pd
import pytest

from calcium_flim_imager.plotting import plot_column_available, plot_trace_dataframe


def test_plot_trace_dataframe_draws_one_line_per_roi() -> None:
    traces = pd.DataFrame(
        {
            "frame": [0, 1, 0, 1],
            "time_s": [0.0, 0.02, 0.0, 0.02],
            "roi_id": [1, 1, 2, 2],
            "mean_intensity": [10.0, 12.0, 20.0, 25.0],
            "dff": [0.0, 0.2, 0.0, 0.25],
        }
    )

    fig, ax = plot_trace_dataframe(traces, y_column="dff")

    assert len(ax.lines) == 2
    assert ax.get_ylabel() == "dF/F0"
    assert [line.get_label() for line in ax.lines] == ["ROI 1", "ROI 2"]
    fig.canvas.draw()


def test_plot_trace_dataframe_rejects_missing_column() -> None:
    traces = pd.DataFrame(
        {
            "time_s": [0.0],
            "roi_id": [1],
            "mean_intensity": [10.0],
        }
    )

    with pytest.raises(ValueError, match="missing required column"):
        plot_trace_dataframe(traces, y_column="background_corrected_mean")


def test_plot_column_available_checks_trace_table_columns() -> None:
    traces = pd.DataFrame({"time_s": [0.0], "roi_id": [1], "dff": [0.0]})

    assert plot_column_available(traces, "dff")
    assert not plot_column_available(traces, "background_corrected_mean")


def test_plot_trace_dataframe_downsamples_display_only() -> None:
    traces = pd.DataFrame(
        {
            "frame": range(1000),
            "time_s": [index * 0.005 for index in range(1000)],
            "roi_id": [1] * 1000,
            "dff": [float(index) for index in range(1000)],
        }
    )

    fig, ax = plot_trace_dataframe(traces, y_column="dff", max_points=100)

    assert len(traces) == 1000
    assert len(ax.lines[0].get_xdata()) == 100
    fig.canvas.draw()


def test_plot_trace_dataframe_supports_flim_lifetime_columns() -> None:
    traces = pd.DataFrame(
        {
            "frame": [0, 1],
            "time_s": [0.0, 0.02],
            "roi_id": ["ROI_1", "ROI_1"],
            "tau_mean_ns": [2.1, 2.2],
        }
    )

    fig, ax = plot_trace_dataframe(traces, y_column="tau_mean_ns")

    assert ax.get_ylabel() == "Mean lifetime (ns)"
    assert ax.get_title() == "Mean lifetime"
    fig.canvas.draw()
