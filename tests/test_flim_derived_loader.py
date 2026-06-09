from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import tifffile

from calcium_flim_imager.flim.derived_loader import (
    DERIVED_MAP_TYPES,
    load_derived_lifetime_map,
    load_derived_lifetime_maps,
    load_roi_lifetime_traces_csv,
)


def test_load_derived_lifetime_map_tiff_returns_tyx_and_metadata(tmp_path) -> None:
    path = tmp_path / "sample_tau_mean.tif"
    expected = np.arange(3 * 4 * 5, dtype=np.float32).reshape(3, 4, 5)
    tifffile.imwrite(path, expected, photometric="minisblack")

    data, metadata = load_derived_lifetime_map(path)

    np.testing.assert_array_equal(data, expected)
    assert metadata["loader_type"] == "derived_flim_tiff"
    assert metadata["map_type"] == "tau_mean"
    assert metadata["shape"] == (3, 4, 5)
    assert metadata["dtype"] == "float32"
    assert metadata["estimated_n_frames"] == 3


def test_load_derived_lifetime_maps_supports_all_required_map_types(tmp_path) -> None:
    paths = {}
    for map_type in DERIVED_MAP_TYPES:
        path = tmp_path / f"{map_type}.tif"
        tifffile.imwrite(path, np.ones((2, 3), dtype=np.float32))
        paths[map_type] = path

    maps, metadata = load_derived_lifetime_maps(paths)

    assert set(maps) == DERIVED_MAP_TYPES
    assert set(metadata) == DERIVED_MAP_TYPES
    for map_type, data in maps.items():
        assert data.shape == (1, 2, 3)
        assert metadata[map_type]["map_type"] == map_type


def test_load_roi_lifetime_traces_csv_preserves_supported_columns(tmp_path) -> None:
    path = tmp_path / "flim_traces.csv"
    pd.DataFrame(
        {
            "frame": [0, 1, 0, 1],
            "time_s": [0.0, 0.02, 0.0, 0.02],
            "roi_id": ["ROI_1", "ROI_1", "ROI_2", "ROI_2"],
            "photon_count": [100, 110, 200, 205],
            "tau_mean_ns": [2.1, 2.2, 2.4, 2.5],
            "tau_fast_ns": [0.5, 0.6, 0.7, 0.8],
            "tau_slow_ns": [3.0, 3.1, 3.2, 3.3],
            "amp_fast": [0.8, 0.7, 0.6, 0.5],
            "amp_slow": [0.2, 0.3, 0.4, 0.5],
            "f_slow": [0.2, 0.3, 0.4, 0.5],
            "chi_square": [1.0, 1.1, 0.9, 1.2],
        }
    ).to_csv(path, index=False)

    traces, metadata = load_roi_lifetime_traces_csv(path)

    assert traces["frame"].tolist() == [0, 1, 0, 1]
    assert traces["roi_id"].tolist() == ["ROI_1", "ROI_1", "ROI_2", "ROI_2"]
    assert "tau_mean_ns" in traces.columns
    assert "f_slow" in traces.columns
    assert metadata["loader_type"] == "derived_flim_trace_csv"
    assert metadata["n_rois"] == 2
    assert metadata["estimated_n_frames"] == 2
    assert metadata["available_signal_columns"] == [
        "tau_mean_ns",
        "tau_fast_ns",
        "tau_slow_ns",
        "f_slow",
        "photon_count",
    ]


def test_load_roi_lifetime_traces_csv_rejects_missing_required_columns(tmp_path) -> None:
    path = tmp_path / "bad.csv"
    pd.DataFrame({"frame": [0], "tau_mean_ns": [2.0]}).to_csv(path, index=False)

    with pytest.raises(ValueError, match="missing required"):
        load_roi_lifetime_traces_csv(path)


def test_load_roi_lifetime_traces_csv_requires_signal_column(tmp_path) -> None:
    path = tmp_path / "bad.csv"
    pd.DataFrame({"frame": [0], "time_s": [0.0], "roi_id": [1]}).to_csv(path, index=False)

    with pytest.raises(ValueError, match="at least one signal"):
        load_roi_lifetime_traces_csv(path)
