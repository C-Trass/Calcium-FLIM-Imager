"""Synthetic performance benchmark for Calcium FLIM Imager.

This script intentionally does not write or require benchmark data files.
Run from the project root, for example:

    python benchmarks/benchmark_performance.py --quick
"""

from __future__ import annotations

import argparse
from time import perf_counter

import numpy as np

from calcium_flim_imager.analysis.repeat_analysis import (
    average_repeats,
    chunk_trace_windows,
    detect_calcium_events,
    summarise_beat_rate,
)
from calcium_flim_imager.roi import extract_traces


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark synthetic calcium-imaging operations.")
    parser.add_argument("--backend", choices=["auto", "numpy", "cupy"], default="numpy")
    parser.add_argument("--quick", action="store_true", help="Use smaller arrays for a fast smoke benchmark.")
    args = parser.parse_args()

    cases = [(1200, 64, 64), (1600, 64, 64)] if args.quick else [(1000, 512, 512), (4000, 256, 256)]
    for frames, height, width in cases:
        print(f"\nCase: {frames} frames, {height} x {width} pixels, backend={args.backend}")
        timings: dict[str, float] = {}

        start = perf_counter()
        stack = synthetic_stack(frames, height, width)
        timings["synthetic_loading"] = perf_counter() - start

        rois = synthetic_rois(height, width, n_rois=8)
        start = perf_counter()
        traces = extract_traces(stack, rois, frame_interval_ms=5.0, backend=args.backend)
        timings["roi_extraction"] = perf_counter() - start

        start = perf_counter()
        repeats = chunk_trace_windows(traces, window_s=5.0, signal_column="dff")
        average = average_repeats(repeats)
        timings["repeat_averaging"] = perf_counter() - start

        start = perf_counter()
        events = detect_calcium_events(traces, signal_column="dff", smoothing_window_frames=5)
        summary = summarise_beat_rate(events)
        timings["peak_detection"] = perf_counter() - start

        for label, elapsed_s in timings.items():
            print(f"{label:>20}: {elapsed_s:8.3f} s")
        print(f"{'trace rows':>20}: {len(traces):8d}")
        print(f"{'repeat rows':>20}: {len(repeats):8d}")
        print(f"{'average rows':>20}: {len(average):8d}")
        print(f"{'summary rows':>20}: {len(summary):8d}")


def synthetic_stack(frames: int, height: int, width: int) -> np.ndarray:
    rng = np.random.default_rng(42)
    baseline = rng.normal(loc=1000.0, scale=15.0, size=(frames, height, width)).astype(np.float32)
    time_s = np.arange(frames, dtype=np.float32) * 0.005
    transient = 80.0 * np.maximum(0.0, np.sin(2.0 * np.pi * 2.0 * time_s)).astype(np.float32)
    baseline += transient[:, np.newaxis, np.newaxis]
    return baseline


def synthetic_rois(height: int, width: int, *, n_rois: int) -> list[np.ndarray]:
    rois: list[np.ndarray] = []
    margin = max(8, min(height, width) // 20)
    box = max(4, min(height, width) // 12)
    for index in range(n_rois):
        row = index // 4
        col = index % 4
        y0 = margin + row * (box + margin)
        x0 = margin + col * (box + margin)
        y1 = min(height, y0 + box)
        x1 = min(width, x0 + box)
        rois.append(
            np.array(
                [
                    [float(y0), float(x0)],
                    [float(y0), float(x1)],
                    [float(y1), float(x1)],
                    [float(y1), float(x0)],
                ]
            )
        )
    return rois


if __name__ == "__main__":
    main()
