from __future__ import annotations

import numpy as np
import pytest
import tifffile

from calcium_flim_imager import loading


def test_load_single_tiff_stack_returns_data_and_metadata(tmp_path) -> None:
    path = tmp_path / "stack.tif"
    expected = np.arange(4 * 5 * 6, dtype=np.uint16).reshape(4, 5, 6)
    tifffile.imwrite(path, expected, photometric="minisblack")

    data, metadata = loading.load_image(path)

    np.testing.assert_array_equal(data, expected)
    assert data.shape == (4, 5, 6)
    assert data.dtype == np.uint16
    assert metadata["source_path"] == str(path.resolve())
    assert metadata["loader_type"] == "tiff_file"
    assert metadata["original_shape"] == (4, 5, 6)
    assert metadata["dtype"] == "uint16"
    assert metadata["estimated_n_frames"] == 4


def test_load_tiff_folder_uses_natural_sorting(tmp_path) -> None:
    folder = tmp_path / "frames"
    folder.mkdir()
    tifffile.imwrite(folder / "frame_10.tif", np.full((2, 2), 10, dtype=np.uint8))
    tifffile.imwrite(folder / "frame_2.tif", np.full((2, 2), 2, dtype=np.uint8))
    tifffile.imwrite(folder / "frame_1.tif", np.full((2, 2), 1, dtype=np.uint8))

    data, metadata = loading.load_image(folder)

    assert data.shape == (3, 2, 2)
    np.testing.assert_array_equal(data[:, 0, 0], np.array([1, 2, 10], dtype=np.uint8))
    assert data.dtype == np.uint8
    assert metadata["source_path"] == str(folder.resolve())
    assert metadata["loader_type"] == "tiff_folder"
    assert metadata["original_shape"] == (3, 2, 2)
    assert metadata["dtype"] == "uint8"
    assert metadata["estimated_n_frames"] == 3
    assert metadata["file_count"] == 3
    assert metadata["source_files"] == ["frame_1.tif", "frame_2.tif", "frame_10.tif"]


def test_lazy_tiff_folder_falls_back_to_eager_when_dask_is_unavailable(tmp_path, monkeypatch) -> None:
    folder = tmp_path / "frames"
    folder.mkdir()
    tifffile.imwrite(folder / "frame_1.tif", np.full((2, 2), 1, dtype=np.uint8))
    tifffile.imwrite(folder / "frame_2.tif", np.full((2, 2), 2, dtype=np.uint8))

    def fake_import_module(name: str):
        if name.startswith("dask"):
            raise ImportError("Dask unavailable")
        return __import__(name)

    monkeypatch.setattr(loading.importlib, "import_module", fake_import_module)

    data, metadata = loading.load_image(folder, lazy=True)

    assert isinstance(data, np.ndarray)
    assert metadata["lazy_requested"] is True
    assert metadata["lazy"] is False
    assert "loaded TIFF folder eagerly" in metadata["lazy_fallback"]


def test_load_avi_uses_imageio_frames_and_metadata(tmp_path, monkeypatch) -> None:
    path = tmp_path / "movie.avi"
    path.write_bytes(b"synthetic placeholder")
    frames = [
        np.full((2, 3), 1, dtype=np.uint8),
        np.full((2, 3), 3, dtype=np.uint8),
    ]

    def fake_imiter(uri: str):
        assert uri == str(path)
        yield from frames

    monkeypatch.setattr(loading.iio, "imiter", fake_imiter)

    data, metadata = loading.load_image(path)

    assert data.shape == (2, 2, 3)
    np.testing.assert_array_equal(data[:, 0, 0], np.array([1, 3], dtype=np.uint8))
    assert data.dtype == np.uint8
    assert metadata["source_path"] == str(path.resolve())
    assert metadata["loader_type"] == "avi_file"
    assert metadata["original_shape"] == (2, 2, 3)
    assert metadata["dtype"] == "uint8"
    assert metadata["estimated_n_frames"] == 2


def test_identical_rgb_data_is_converted_without_changing_dtype() -> None:
    gray = np.arange(12, dtype=np.uint16).reshape(3, 4)
    rgb = np.stack([gray, gray, gray], axis=-1)

    data = loading.normalize_to_tyx(rgb)

    assert data.shape == (1, 3, 4)
    assert data.dtype == np.uint16
    np.testing.assert_array_equal(data[0], gray)


def test_nonidentical_rgb_data_is_rejected() -> None:
    rgb = np.zeros((3, 4, 3), dtype=np.uint8)
    rgb[..., 1] = 1

    with pytest.raises(ValueError, match="RGB data.*cannot be safely converted"):
        loading.normalize_to_tyx(rgb)


def test_unsupported_dimensionality_has_clear_error() -> None:
    data = np.zeros((1, 2, 3, 4, 5), dtype=np.uint8)

    with pytest.raises(ValueError, match="Unsupported image dimensionality 5"):
        loading.normalize_to_tyx(data)
