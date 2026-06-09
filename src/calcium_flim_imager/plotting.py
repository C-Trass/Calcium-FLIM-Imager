"""Plotting helpers for ROI fluorescence traces."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from calcium_flim_imager.perf import time_block
from calcium_flim_imager.roi import ROITrace

PLOT_COLUMNS = {
    "mean_intensity": ("Raw mean intensity", "Mean fluorescence intensity"),
    "background_corrected_mean": ("Background-corrected intensity", "Background-corrected intensity"),
    "dff": ("dF/F0", "dF/F0"),
    "tau_mean_ns": ("Mean lifetime", "Mean lifetime (ns)"),
    "tau_fast_ns": ("Fast lifetime", "Fast lifetime (ns)"),
    "tau_slow_ns": ("Slow lifetime", "Slow lifetime (ns)"),
    "f_slow": ("Slow fraction", "Slow fraction"),
    "photon_count": ("Photon count", "Photon count"),
}


def plot_traces(traces: Sequence[ROITrace]):
    """Create a Matplotlib figure showing ROI mean intensity over time."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    for trace in traces:
        ax.plot(trace.time_s, trace.mean_intensity, label=f"ROI {trace.roi_id}")

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Mean fluorescence intensity")
    ax.set_title("ROI fluorescence traces")
    ax.legend(loc="best")
    fig.tight_layout()
    return fig, ax


def plot_trace_dataframe(traces, *, y_column: str = "mean_intensity", ax=None, max_points: int | None = None):
    """Plot a tidy ROI trace DataFrame with one line per ROI."""
    with time_block("plot ROI traces"):
        _validate_trace_dataframe(traces, y_column)

        if ax is None:
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots()
        else:
            fig = ax.figure
            ax.clear()

        label, y_label = PLOT_COLUMNS.get(y_column, (y_column, y_column))
        for roi_id, roi_trace in traces.groupby("roi_id", sort=False):
            x, y = _downsample_xy(
                roi_trace["time_s"].to_numpy(),
                roi_trace[y_column].to_numpy(),
                max_points=max_points,
            )
            ax.plot(
                x,
                y,
                label=f"ROI {roi_id}",
            )

        ax.set_xlabel("Time (s)")
        ax.set_ylabel(y_label)
        ax.set_title(label)
        ax.legend(loc="best")
        fig.tight_layout()
        return fig, ax


def plot_column_available(traces, y_column: str) -> bool:
    """Return whether a trace table contains the requested plot column."""
    return traces is not None and y_column in traces.columns


def plot_repeat_overlay(repeat_df, *, ax=None, max_points: int | None = None):
    """Plot individual repeat windows overlaid from zero to the window duration."""
    with time_block("plot repeat overlay"):
        _validate_repeat_dataframe(repeat_df)
        fig, ax = _figure_and_axes(ax)

        for (roi_id, repeat_id), repeat in repeat_df.groupby(["roi_id", "repeat_id"], sort=False):
            x, y = _downsample_xy(
                repeat["repeat_time_s"].to_numpy(),
                repeat["signal"].to_numpy(),
                max_points=max_points,
            )
            ax.plot(
                x,
                y,
                alpha=0.25,
                linewidth=0.8,
                label=f"ROI {roi_id}" if repeat_id == repeat_df["repeat_id"].min() else None,
            )

        ax.set_xlabel("Repeat time (s)")
        ax.set_ylabel("Signal")
        ax.set_title("Repeat windows")
        ax.legend(loc="best")
        fig.tight_layout()
        return fig, ax


def plot_average_repeat(average_df, *, shading: str = "sem", ax=None, max_points: int | None = None):
    """Plot mean repeat curves with optional SD or SEM shading."""
    with time_block("plot average repeat"):
        _validate_average_dataframe(average_df)
        fig, ax = _figure_and_axes(ax)

        shading = shading.lower()
        if shading not in {"none", "sd", "sem"}:
            raise ValueError("shading must be 'none', 'sd', or 'sem'")

        for roi_id, average in average_df.groupby("roi_id", sort=False):
            x_full = average["repeat_time_s"].to_numpy()
            mean_full = average["mean_signal"].to_numpy()
            x, mean, indices = _downsample_with_indices(x_full, mean_full, max_points=max_points)
            ax.plot(x, mean, linewidth=2.0, label=f"ROI {roi_id}")

            if shading != "none":
                spread_column = "sd_signal" if shading == "sd" else "sem_signal"
                spread = average[spread_column].to_numpy()[indices]
                ax.fill_between(x, mean - spread, mean + spread, alpha=0.2)

        ax.set_xlabel("Repeat time (s)")
        ax.set_ylabel("Mean signal")
        ax.set_title("Average calcium transient")
        ax.legend(loc="best")
        fig.tight_layout()
        return fig, ax


def plot_repeat_average_with_overlay(
    repeat_df,
    average_df,
    *,
    shading: str = "sem",
    ax=None,
    max_points: int | None = None,
):
    """Plot individual repeats with the mean repeat curve on top."""
    with time_block("plot repeat average with overlay"):
        _validate_repeat_dataframe(repeat_df)
        _validate_average_dataframe(average_df)
        fig, ax = _figure_and_axes(ax)

        for (_roi_id, _repeat_id), repeat in repeat_df.groupby(["roi_id", "repeat_id"], sort=False):
            x, y = _downsample_xy(
                repeat["repeat_time_s"].to_numpy(),
                repeat["signal"].to_numpy(),
                max_points=max_points,
            )
            ax.plot(
                x,
                y,
                alpha=0.18,
                linewidth=0.7,
                color="0.55",
            )

        shading = shading.lower()
        if shading not in {"none", "sd", "sem"}:
            raise ValueError("shading must be 'none', 'sd', or 'sem'")

        for roi_id, average in average_df.groupby("roi_id", sort=False):
            x_full = average["repeat_time_s"].to_numpy()
            mean_full = average["mean_signal"].to_numpy()
            x, mean, indices = _downsample_with_indices(x_full, mean_full, max_points=max_points)
            ax.plot(x, mean, linewidth=2.2, label=f"ROI {roi_id} mean")
            if shading != "none":
                spread_column = "sd_signal" if shading == "sd" else "sem_signal"
                spread = average[spread_column].to_numpy()[indices]
                ax.fill_between(x, mean - spread, mean + spread, alpha=0.2)

        ax.set_xlabel("Repeat time (s)")
        ax.set_ylabel("Signal")
        ax.set_title("Average calcium transient")
        ax.legend(loc="best")
        fig.tight_layout()
        return fig, ax


def plot_detected_events(trace_df, events_df, *, signal_column: str = "dff", ax=None, max_points: int | None = None):
    """Plot traces with detected peaks and troughs marked."""
    with time_block("plot detected events"):
        _validate_trace_dataframe(trace_df, signal_column)
        required_event_columns = {"roi_id", "peak_time_s", "peak_amplitude", "trough_time_s", "trough_amplitude", "status"}
        missing = required_event_columns.difference(events_df.columns)
        if missing:
            missing_text = ", ".join(sorted(missing))
            raise ValueError(f"Event table is missing required column(s): {missing_text}")

        fig, ax = _figure_and_axes(ax)
        for roi_id, trace in trace_df.groupby("roi_id", sort=False):
            x, y = _downsample_xy(
                trace["time_s"].to_numpy(),
                trace[signal_column].to_numpy(),
                max_points=max_points,
            )
            ax.plot(x, y, label=f"ROI {roi_id}")
            events = events_df[(events_df["roi_id"] == roi_id) & (events_df["status"] == "ok")]
            ax.scatter(events["peak_time_s"], events["peak_amplitude"], marker="^", s=32, label=f"ROI {roi_id} peaks")
            troughs = events.dropna(subset=["trough_time_s", "trough_amplitude"])
            ax.scatter(troughs["trough_time_s"], troughs["trough_amplitude"], marker="v", s=32, label=f"ROI {roi_id} troughs")

        ax.set_xlabel("Time (s)")
        ax.set_ylabel(PLOT_COLUMNS.get(signal_column, (signal_column, signal_column))[1])
        ax.set_title("Detected calcium events")
        ax.legend(loc="best")
        fig.tight_layout()
        return fig, ax


def _validate_trace_dataframe(traces, y_column: str) -> None:
    if traces is None or traces.empty:
        raise ValueError("No ROI traces are available to plot")

    required_columns = {"time_s", "roi_id", y_column}
    missing = required_columns.difference(traces.columns)
    if missing:
        missing_text = ", ".join(sorted(missing))
        raise ValueError(f"Trace table is missing required column(s): {missing_text}")


def _validate_repeat_dataframe(repeats) -> None:
    required_columns = {"roi_id", "repeat_id", "repeat_time_s", "signal"}
    missing = required_columns.difference(repeats.columns)
    if missing:
        missing_text = ", ".join(sorted(missing))
        raise ValueError(f"Repeat table is missing required column(s): {missing_text}")
    if repeats.empty:
        raise ValueError("No repeat windows are available to plot")


def _validate_average_dataframe(average) -> None:
    required_columns = {"roi_id", "repeat_time_s", "mean_signal", "sd_signal", "sem_signal"}
    missing = required_columns.difference(average.columns)
    if missing:
        missing_text = ", ".join(sorted(missing))
        raise ValueError(f"Average repeat table is missing required column(s): {missing_text}")
    if average.empty:
        raise ValueError("No average repeat curve is available to plot")


def _figure_and_axes(ax):
    if ax is None:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
    else:
        fig = ax.figure
        ax.clear()
    return fig, ax


def _downsample_xy(x, y, *, max_points: int | None):
    x_downsampled, y_downsampled, _indices = _downsample_with_indices(x, y, max_points=max_points)
    return x_downsampled, y_downsampled


def _downsample_with_indices(x, y, *, max_points: int | None):
    x = np.asarray(x)
    y = np.asarray(y)
    if max_points is None or max_points <= 0 or x.size <= max_points:
        indices = np.arange(x.size)
        return x, y, indices

    indices = np.unique(np.linspace(0, x.size - 1, int(max_points), dtype=int))
    return x[indices], y[indices], indices
