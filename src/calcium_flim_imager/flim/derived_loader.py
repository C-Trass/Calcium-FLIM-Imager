"""Load precomputed FLIM-derived outputs.

This module supports already-derived lifetime maps and ROI traces. It does not
parse PicoQuant PTU files or perform FLIM lifetime fitting.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

from calcium_flim_imager.loading import normalize_to_tyx
from calcium_flim_imager.perf import time_block

DERIVED_MAP_TYPES = {
    "tau_mean",
    "tau_fast",
    "tau_slow",
    "f_slow",
    "photon_count",
    "chi_square",
}

FLIM_TRACE_COLUMNS = [
    "frame",
    "time_s",
    "roi_id",
    "photon_count",
    "tau_mean_ns",
    "tau_fast_ns",
    "tau_slow_ns",
    "amp_fast",
    "amp_slow",
    "f_slow",
    "chi_square",
]

REQUIRED_FLIM_TRACE_COLUMNS = ["frame", "time_s", "roi_id"]
FLIM_SIGNAL_COLUMNS = [
    "tau_mean_ns",
    "tau_fast_ns",
    "tau_slow_ns",
    "f_slow",
    "photon_count",
]


def load_derived_lifetime_map(path: str | Path, *, map_type: str | None = None) -> tuple[np.ndarray, dict]:
    """Load one precomputed FLIM-derived TIFF map stack as ``(T, Y, X)``."""
    input_path = Path(path)
    if not input_path.exists():
        raise FileNotFoundError(input_path)
    if input_path.suffix.lower() not in {".tif", ".tiff"}:
        raise ValueError("Derived lifetime maps must be TIFF files")

    resolved_map_type = _resolve_map_type(input_path, map_type)
    with time_block(f"derived FLIM map loading ({resolved_map_type})"):
        raw_data = tifffile.imread(input_path)
        data = normalize_to_tyx(np.asarray(raw_data))

    metadata = {
        "source_path": str(input_path.resolve()),
        "loader_type": "derived_flim_tiff",
        "map_type": resolved_map_type,
        "original_shape": tuple(int(dim) for dim in np.asarray(raw_data).shape),
        "shape": tuple(int(dim) for dim in data.shape),
        "dtype": str(data.dtype),
        "estimated_n_frames": int(data.shape[0]),
    }
    return data, metadata


def load_derived_lifetime_maps(paths: Mapping[str, str | Path]) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
    """Load multiple precomputed FLIM-derived TIFF map stacks."""
    maps: dict[str, np.ndarray] = {}
    metadata: dict[str, dict] = {}
    for map_type, path in paths.items():
        data, map_metadata = load_derived_lifetime_map(path, map_type=map_type)
        maps[map_type] = data
        metadata[map_type] = map_metadata
    return maps, metadata


def load_roi_lifetime_traces_csv(path: str | Path) -> tuple[pd.DataFrame, dict]:
    """Load precomputed ROI lifetime traces from CSV."""
    input_path = Path(path)
    if not input_path.exists():
        raise FileNotFoundError(input_path)
    if input_path.suffix.lower() != ".csv":
        raise ValueError("ROI lifetime traces must be loaded from a CSV file")

    with time_block("derived FLIM ROI trace CSV loading"):
        traces = pd.read_csv(input_path)

    _validate_trace_columns(traces)
    traces = _normalise_trace_columns(traces)
    metadata = {
        "source_path": str(input_path.resolve()),
        "loader_type": "derived_flim_trace_csv",
        "columns": list(traces.columns),
        "n_rows": int(len(traces)),
        "n_rois": int(traces["roi_id"].nunique()),
        "estimated_n_frames": int(traces["frame"].nunique()),
        "available_signal_columns": [column for column in FLIM_SIGNAL_COLUMNS if column in traces.columns],
    }
    return traces, metadata


def _resolve_map_type(path: Path, map_type: str | None) -> str:
    if map_type is not None:
        return _validate_map_type(map_type)

    stem = path.stem.lower()
    for candidate in DERIVED_MAP_TYPES:
        if candidate in stem:
            return candidate
    supported = ", ".join(sorted(DERIVED_MAP_TYPES))
    raise ValueError(f"Could not infer derived map type from filename. Supported map types: {supported}")


def _validate_map_type(map_type: str) -> str:
    normalised = map_type.lower()
    if normalised not in DERIVED_MAP_TYPES:
        supported = ", ".join(sorted(DERIVED_MAP_TYPES))
        raise ValueError(f"Unsupported derived map type '{map_type}'. Supported map types: {supported}")
    return normalised


def _validate_trace_columns(traces: pd.DataFrame) -> None:
    missing = [column for column in REQUIRED_FLIM_TRACE_COLUMNS if column not in traces.columns]
    if missing:
        missing_text = ", ".join(missing)
        raise ValueError(f"FLIM trace CSV is missing required column(s): {missing_text}")

    if not any(column in traces.columns for column in FLIM_SIGNAL_COLUMNS):
        supported = ", ".join(FLIM_SIGNAL_COLUMNS)
        raise ValueError(f"FLIM trace CSV must include at least one signal column: {supported}")


def _normalise_trace_columns(traces: pd.DataFrame) -> pd.DataFrame:
    traces = traces.copy()
    traces["frame"] = traces["frame"].astype(int)
    numeric_columns = [column for column in traces.columns if column != "roi_id"]
    for column in numeric_columns:
        traces[column] = pd.to_numeric(traces[column], errors="coerce")
    ordered_columns = [column for column in FLIM_TRACE_COLUMNS if column in traces.columns]
    extra_columns = [column for column in traces.columns if column not in ordered_columns]
    return traces.loc[:, ordered_columns + extra_columns]
