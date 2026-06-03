"""Image stack loading utilities."""

from __future__ import annotations

import importlib
import os
import re
from pathlib import Path
from typing import Iterable

import imageio.v3 as iio
import numpy as np
import tifffile

from calcium_flim_imager.perf import time_block

TIFF_EXTENSIONS = {".tif", ".tiff"}
AVI_EXTENSIONS = {".avi"}
LAZY_ENV_VAR = "CALCIUM_FLIM_IMAGER_LAZY"


def load_image(path: str | Path, *, lazy: bool | None = None) -> tuple[np.ndarray, dict]:
    """Load an image stack and metadata from a TIFF, TIFF folder, or AVI.

    The returned image data is always shaped as `(T, Y, X)`. Grayscale data
    preserves its dtype. RGB/RGBA data is accepted only when the first three
    channels are identical, allowing grayscale movies encoded as RGB to be
    collapsed without changing intensity values or dtype.

    Lazy loading is currently supported only for TIFF folders and requires the
    optional Dask dependency.
    """
    with time_block("image loading total"):
        input_path = Path(path)
        if not input_path.exists():
            raise FileNotFoundError(input_path)

        lazy_requested = _lazy_requested(lazy)
        if input_path.is_dir():
            return _load_tiff_folder_with_metadata(input_path, lazy=lazy_requested)

        suffix = input_path.suffix.lower()
        if suffix in TIFF_EXTENSIONS:
            data, metadata = _load_tiff_file_with_metadata(input_path)
            metadata["lazy"] = False
            metadata["lazy_requested"] = lazy_requested
            return data, metadata
        if suffix in AVI_EXTENSIONS:
            data, metadata = _load_avi_file_with_metadata(input_path)
            metadata["lazy"] = False
            metadata["lazy_requested"] = lazy_requested
            return data, metadata

        supported = ", ".join(sorted(TIFF_EXTENSIONS | AVI_EXTENSIONS))
        raise ValueError(f"Unsupported image stack format '{suffix}'. Supported file types: {supported}")


def load_image_stack(path: str | Path) -> np.ndarray:
    """Load an image stack from a TIFF, TIFF folder, or AVI as `(T, Y, X)`.

    This compatibility wrapper returns only the image data. New code should use
    :func:`load_image` to receive metadata alongside the stack.
    """
    data, _metadata = load_image(path)
    return data


def load_tiff_file(path: str | Path) -> np.ndarray:
    """Load a single TIFF or multi-page TIFF file as `(T, Y, X)`."""
    data, _metadata = _load_tiff_file_with_metadata(Path(path))
    return data


def load_tiff_folder(path: str | Path) -> np.ndarray:
    """Load a folder of sequential TIFF files as one `(T, Y, X)` stack."""
    data, _metadata = _load_tiff_folder_with_metadata(Path(path))
    return data


def load_avi_file(path: str | Path) -> np.ndarray:
    """Load an AVI movie as `(T, Y, X)` using imageio."""
    data, _metadata = _load_avi_file_with_metadata(Path(path))
    return data


def normalize_to_tyx(data: np.ndarray) -> np.ndarray:
    """Normalize image-like data into a NumPy array with shape `(T, Y, X)`."""
    return _normalize_to_tyx(data, source_description="image data")


def _load_tiff_file_with_metadata(path: Path) -> tuple[np.ndarray, dict]:
    with time_block("TIFF file read"):
        raw_data = tifffile.imread(path)
    with time_block("image normalization"):
        data = _normalize_to_tyx(raw_data, source_description=str(path))
    metadata = _build_metadata(
        source_path=path,
        loader_type="tiff_file",
        original_shape=np.asarray(raw_data).shape,
        data=data,
    )
    return data, metadata


def _load_tiff_folder_with_metadata(folder: Path, *, lazy: bool = False) -> tuple[np.ndarray, dict]:
    tiff_paths = sorted(
        (child for child in folder.iterdir() if child.is_file() and child.suffix.lower() in TIFF_EXTENSIONS),
        key=_natural_sort_key,
    )
    if not tiff_paths:
        raise ValueError(f"No TIFF files found in {folder}")

    if lazy:
        lazy_result = _load_tiff_folder_lazy(folder, tiff_paths)
        if lazy_result is not None:
            return lazy_result

    stacks: list[np.ndarray] = []
    original_shapes: list[tuple[int, ...]] = []
    with time_block("TIFF folder frame reads"):
        for tiff_path in tiff_paths:
            raw_data = tifffile.imread(tiff_path)
            raw_array = np.asarray(raw_data)
            original_shapes.append(_shape_tuple(raw_array.shape))
            stacks.append(_normalize_to_tyx(raw_array, source_description=str(tiff_path)))

    _validate_folder_stacks(stacks, tiff_paths)
    with time_block("TIFF folder stack concatenate"):
        data = np.concatenate(stacks, axis=0)
    metadata = _build_metadata(
        source_path=folder,
        loader_type="tiff_folder",
        original_shape=_combined_folder_original_shape(original_shapes, data.shape),
        data=data,
    )
    metadata["file_count"] = len(tiff_paths)
    metadata["source_files"] = [path.name for path in tiff_paths]
    metadata["lazy"] = False
    metadata["lazy_requested"] = lazy
    if lazy:
        metadata["lazy_fallback"] = "Dask is not installed or could not be imported; loaded TIFF folder eagerly."
    return data, metadata


def _load_avi_file_with_metadata(path: Path) -> tuple[np.ndarray, dict]:
    with time_block("AVI frame read"):
        frames = [np.asarray(frame) for frame in iio.imiter(str(path))]
    if not frames:
        raise ValueError(f"No frames found in {path}")

    _validate_frame_shapes(frames, path)
    raw_shape = (len(frames),) + _shape_tuple(frames[0].shape)
    with time_block("AVI frame normalization"):
        data = _avi_frames_to_tyx(frames, path)
    metadata = _build_metadata(
        source_path=path,
        loader_type="avi_file",
        original_shape=raw_shape,
        data=data,
    )
    return data, metadata


def _load_tiff_folder_lazy(folder: Path, tiff_paths: list[Path]) -> tuple[np.ndarray, dict] | None:
    try:
        dask = importlib.import_module("dask")
        da = importlib.import_module("dask.array")
    except Exception:
        return None

    with time_block("TIFF folder lazy graph setup"):
        sample_raw = tifffile.imread(tiff_paths[0])
        sample = _normalize_to_tyx(np.asarray(sample_raw), source_description=str(tiff_paths[0]))
        delayed_arrays = []
        for tiff_path in tiff_paths:
            delayed_read = dask.delayed(_read_tiff_normalized)(tiff_path)
            delayed_arrays.append(da.from_delayed(delayed_read, shape=sample.shape, dtype=sample.dtype))

        data = da.concatenate(delayed_arrays, axis=0)

    metadata = _build_metadata(
        source_path=folder,
        loader_type="tiff_folder_lazy_dask",
        original_shape=(len(tiff_paths),) + _shape_tuple(np.asarray(sample_raw).shape),
        data=data,
    )
    metadata["file_count"] = len(tiff_paths)
    metadata["source_files"] = [path.name for path in tiff_paths]
    metadata["lazy"] = True
    metadata["lazy_requested"] = True
    metadata["lazy_backend"] = "dask"
    return data, metadata


def _read_tiff_normalized(path: Path) -> np.ndarray:
    raw_data = tifffile.imread(path)
    return _normalize_to_tyx(np.asarray(raw_data), source_description=str(path))


def _avi_frames_to_tyx(frames: list[np.ndarray], path: Path) -> np.ndarray:
    frame_ndim = frames[0].ndim
    stack = np.stack(frames, axis=0)

    if frame_ndim == 2:
        return stack
    if frame_ndim == 3:
        return _normalize_to_tyx(stack, source_description=str(path))

    raise ValueError(
        f"Unsupported AVI frame dimensionality {frame_ndim} for frame shape {frames[0].shape} in {path}. "
        "Expected grayscale frames shaped as (Y, X) or RGB/RGBA frames shaped as (Y, X, C)."
    )


def _normalize_to_tyx(data: np.ndarray, *, source_description: str) -> np.ndarray:
    array = np.asarray(data)
    if array.size == 0:
        raise ValueError(f"{source_description} is empty")
    if array.ndim > 4:
        raise ValueError(
            f"Unsupported image dimensionality {array.ndim} for shape {array.shape} in {source_description}. "
            "Expected grayscale data shaped as (Y, X) or (T, Y, X), or RGB/RGBA data shaped as "
            "(Y, X, C), (T, Y, X, C), or (T, C, Y, X)."
        )

    array = np.squeeze(array)

    if array.ndim == 2:
        return array[np.newaxis, :, :]

    if array.ndim == 3:
        if _looks_like_yxc(array):
            return _rgb_to_grayscale_if_safe(array, source_description)[np.newaxis, :, :]
        return array

    if array.ndim == 4:
        if _looks_like_tyxc(array):
            return _rgb_to_grayscale_if_safe(array, source_description)
        if _looks_like_tcyx(array):
            return _rgb_to_grayscale_if_safe(np.moveaxis(array, 1, -1), source_description)
        raise ValueError(
            f"Unsupported 4D image shape {array.shape} in {source_description}. "
            "Expected (T, Y, X, C) or (T, C, Y, X) with C equal to 3 or 4 for RGB/RGBA data."
        )

    raise ValueError(
        f"Unsupported image dimensionality {array.ndim} for shape {array.shape} in {source_description}. "
        "Expected grayscale data shaped as (Y, X) or (T, Y, X), or RGB/RGBA data shaped as "
        "(Y, X, C), (T, Y, X, C), or (T, C, Y, X)."
    )


def _rgb_to_grayscale_if_safe(array: np.ndarray, source_description: str) -> np.ndarray:
    channels = array[..., :3]
    if not (np.array_equal(channels[..., 0], channels[..., 1]) and np.array_equal(channels[..., 0], channels[..., 2])):
        raise ValueError(
            f"RGB data in {source_description} cannot be safely converted to grayscale because the "
            "red, green, and blue channels differ. Convert this data explicitly before loading."
        )
    return channels[..., 0]


def _looks_like_yxc(array: np.ndarray) -> bool:
    return array.ndim == 3 and array.shape[-1] in (3, 4)


def _looks_like_tyxc(array: np.ndarray) -> bool:
    return array.ndim == 4 and array.shape[-1] in (3, 4)


def _looks_like_tcyx(array: np.ndarray) -> bool:
    return array.ndim == 4 and array.shape[1] in (3, 4)


def _validate_folder_stacks(stacks: Iterable[np.ndarray], paths: Iterable[Path]) -> None:
    stacks = list(stacks)
    paths = list(paths)
    first_shape = stacks[0].shape[1:]
    first_dtype = stacks[0].dtype

    for stack, path in zip(stacks, paths, strict=True):
        if stack.ndim != 3:
            raise ValueError(f"{path} did not load as a 3D stack")
        if stack.shape[1:] != first_shape:
            raise ValueError(
                f"Spatial shape mismatch in {path}: expected {first_shape}, found {stack.shape[1:]}"
            )
        if stack.dtype != first_dtype:
            raise ValueError(
                f"TIFF folder contains mixed dtypes. Expected {first_dtype}, found {stack.dtype} in {path}."
            )


def _validate_frame_shapes(frames: Iterable[np.ndarray], path: Path) -> None:
    frames = list(frames)
    first_shape = frames[0].shape
    first_dtype = frames[0].dtype

    for index, frame in enumerate(frames):
        if frame.shape != first_shape:
            raise ValueError(
                f"AVI frame shape mismatch in {path} at frame {index}: expected {first_shape}, found {frame.shape}"
            )
        if frame.dtype != first_dtype:
            raise ValueError(
                f"AVI frame dtype mismatch in {path} at frame {index}: expected {first_dtype}, found {frame.dtype}"
            )


def _build_metadata(
    *,
    source_path: Path,
    loader_type: str,
    original_shape: Iterable[int],
    data: np.ndarray,
) -> dict:
    return {
        "source_path": str(source_path.resolve()),
        "loader_type": loader_type,
        "original_shape": _shape_tuple(original_shape),
        "dtype": str(data.dtype),
        "estimated_n_frames": int(data.shape[0]),
    }


def _combined_folder_original_shape(
    original_shapes: list[tuple[int, ...]],
    loaded_shape: tuple[int, ...],
) -> tuple[int, ...]:
    if len(set(original_shapes)) == 1:
        return (len(original_shapes),) + original_shapes[0]
    return _shape_tuple(loaded_shape)


def _shape_tuple(shape: Iterable[int]) -> tuple[int, ...]:
    return tuple(int(dim) for dim in shape)


def _natural_sort_key(path: Path) -> list[int | str]:
    parts = re.split(r"(\d+)", path.name.lower())
    return [int(part) if part.isdigit() else part for part in parts]


def _lazy_requested(lazy: bool | None) -> bool:
    if lazy is not None:
        return bool(lazy)
    return os.environ.get(LAZY_ENV_VAR, "").lower() in {"1", "true", "yes", "on"}
