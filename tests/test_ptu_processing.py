from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from calcium_flim_imager.flim.ptu_processing import (
    PTUPhotonData,
    PTUProcessingError,
    extract_roi_lifetime_traces,
    process_ptu_file,
    read_ptu_file,
    reconstruct_frame_time_series,
    reconstruct_photon_count_image,
)


def test_read_mock_ptu_like_npz_and_reconstruct_image(tmp_path) -> None:
    path = tmp_path / "mock.ptu"
    _write_mock_ptu_npz(
        path,
        microtime_ns=np.array([1.0, 2.0, 3.0, 4.0]),
        frame=np.array([0, 0, 1, 1]),
        y=np.array([0, 0, 1, 1]),
        x=np.array([0, 1, 0, 1]),
    )

    photons = read_ptu_file(path)
    image = reconstruct_photon_count_image(photons, image_shape=(2, 2))
    time_series = reconstruct_frame_time_series(photons)

    assert photons.n_photons == 4
    assert image.shape == (2, 2, 2)
    assert image[0, 0, 0] == 1
    assert image[1, 1, 1] == 1
    pd.testing.assert_frame_equal(
        time_series,
        pd.DataFrame({"frame": np.array([0, 1]), "photon_count": np.array([2, 2])}),
    )


def test_reconstruct_image_reports_missing_scanner_information() -> None:
    photons = PTUPhotonData(microtime_ns=np.array([1.0, 2.0, 3.0]))

    with pytest.raises(PTUProcessingError, match="scanner/frame marker information"):
        reconstruct_photon_count_image(photons)


def test_extract_roi_lifetime_traces_from_mock_photons() -> None:
    photons = _synthetic_photons()
    masks = {
        "ROI_left": np.array(
            [
                [True, False, False, False],
                [True, False, False, False],
                [False, False, False, False],
                [False, False, False, False],
            ]
        ),
        "ROI_right": np.array(
            [
                [False, False, True, False],
                [False, False, True, False],
                [False, False, False, False],
                [False, False, False, False],
            ]
        ),
    }

    traces = extract_roi_lifetime_traces(
        photons,
        masks,
        image_shape=(4, 4),
        frame_interval_s=0.5,
        bins=32,
    )

    assert set(traces["roi_id"]) == {"ROI_left", "ROI_right"}
    assert set(traces["frame"]) == {0, 1}
    assert traces["photon_count"].min() > 0
    assert np.isfinite(traces["tau_mean_ns"]).all()
    assert np.isfinite(traces["chi_square"]).all()


def test_process_ptu_file_exports_roi_lifetime_csv_and_metadata(tmp_path) -> None:
    ptu_path = tmp_path / "mock.ptu"
    photons = _synthetic_photons()
    _write_mock_ptu_npz(
        ptu_path,
        microtime_ns=photons.microtime_ns,
        frame=photons.frame,
        y=photons.y,
        x=photons.x,
        macrotime_s=photons.macrotime_s,
    )
    mask_path = tmp_path / "roi.npy"
    np.save(mask_path, np.ones((4, 4), dtype=bool))
    output_dir = tmp_path / "out"

    traces, metadata = process_ptu_file(
        ptu_path,
        output_dir=output_dir,
        roi_mask_paths=[mask_path],
        image_shape=(4, 4),
        frame_interval_s=0.5,
        bins=32,
    )

    exported_traces = pd.read_csv(output_dir / "roi_lifetime_traces.csv")
    exported_metadata = json.loads((output_dir / "metadata.json").read_text())

    assert not traces.empty
    assert list(exported_traces.columns) == [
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
    assert metadata["pixelwise_fitting"] is False
    assert exported_metadata["workflow"] == "experimental_ptu_roi_processing"
    assert exported_metadata["exports"]["roi_lifetime_traces_csv"] == "roi_lifetime_traces.csv"


def _synthetic_photons() -> PTUPhotonData:
    rng = np.random.default_rng(123)
    frames = []
    ys = []
    xs = []
    microtimes = []
    macrotimes = []
    for frame_id in range(2):
        for y, x, tau in [(0, 0, 2.0), (1, 0, 2.0), (0, 2, 3.0), (1, 2, 3.0)]:
            values = rng.exponential(scale=tau, size=160)
            frames.append(np.full(values.size, frame_id, dtype=int))
            ys.append(np.full(values.size, y, dtype=int))
            xs.append(np.full(values.size, x, dtype=int))
            microtimes.append(values)
            macrotimes.append(np.full(values.size, frame_id * 0.5, dtype=float))

    return PTUPhotonData(
        microtime_ns=np.concatenate(microtimes),
        frame=np.concatenate(frames),
        y=np.concatenate(ys),
        x=np.concatenate(xs),
        macrotime_s=np.concatenate(macrotimes),
        metadata={"reader": "test"},
    )


def _write_mock_ptu_npz(path, **arrays) -> None:
    with path.open("wb") as file:
        np.savez(file, **arrays)
