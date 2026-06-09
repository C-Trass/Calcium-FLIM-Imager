"""Experimental command-line PTU processing workflow.

This module is intentionally separate from the napari GUI. It provides a
small, ROI-level first pass for PTU-like photon streams and avoids pixelwise
FLIM fitting.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from calcium_flim_imager.flim.derived_loader import FLIM_TRACE_COLUMNS
from calcium_flim_imager.perf import time_block


class PTUProcessingError(RuntimeError):
    """Raised when experimental PTU processing cannot continue."""


@dataclass(frozen=True)
class PTUPhotonData:
    """Photon stream data needed by the experimental processor."""

    microtime_ns: np.ndarray
    frame: np.ndarray | None = None
    x: np.ndarray | None = None
    y: np.ndarray | None = None
    macrotime_s: np.ndarray | None = None
    metadata: dict[str, Any] | None = None

    @property
    def n_photons(self) -> int:
        return int(self.microtime_ns.size)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for ``calcium-flim-process-ptu``."""
    args = _build_parser().parse_args(argv)
    try:
        process_ptu_file(
            args.ptu,
            output_dir=args.output_dir,
            roi_mask_paths=args.roi_mask,
            image_shape=_shape_from_args(args.image_shape),
            frame_interval_s=args.frame_interval_s,
            bins=args.bins,
        )
    except Exception as exc:
        raise SystemExit(f"calcium-flim-process-ptu failed: {exc}") from exc


def process_ptu_file(
    ptu_path: str | Path,
    *,
    output_dir: str | Path,
    roi_mask_paths: list[str | Path] | None = None,
    image_shape: tuple[int, int] | None = None,
    frame_interval_s: float | None = None,
    bins: int = 128,
) -> tuple[pd.DataFrame, dict]:
    """Process a PTU file experimentally and export ROI traces plus metadata."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    with time_block("experimental PTU processing"):
        photons = read_ptu_file(ptu_path)
        time_series = _try_reconstruct_frame_time_series(photons)
        if time_series is not None:
            time_series.to_csv(output_path / "photon_count_timeseries.csv", index=False)
        image = reconstruct_photon_count_image(photons, image_shape=image_shape)
        masks = load_roi_masks(roi_mask_paths, image.shape[1:]) if roi_mask_paths else _whole_image_mask(image.shape[1:])
        traces = extract_roi_lifetime_traces(
            photons,
            masks,
            image_shape=image.shape[1:],
            frame_interval_s=frame_interval_s,
            bins=bins,
        )

    metadata = {
        "source_path": str(Path(ptu_path).resolve()),
        "workflow": "experimental_ptu_roi_processing",
        "raw_ptu_parser": "experimental",
        "pixelwise_fitting": False,
        "n_photons": photons.n_photons,
        "n_frames": int(image.shape[0]),
        "image_shape": tuple(int(dim) for dim in image.shape),
        "n_rois": int(traces["roi_id"].nunique()) if not traces.empty else 0,
        "roi_masks_supplied": bool(roi_mask_paths),
        "exports": {
            "roi_lifetime_traces_csv": "roi_lifetime_traces.csv",
            "metadata_json": "metadata.json",
            "photon_count_timeseries_csv": "photon_count_timeseries.csv" if time_series is not None else None,
        },
        "input_metadata": photons.metadata or {},
    }

    traces.to_csv(output_path / "roi_lifetime_traces.csv", index=False)
    with (output_path / "metadata.json").open("w", encoding="utf-8") as json_file:
        json.dump(_json_safe(metadata), json_file, indent=2)

    return traces, metadata


def read_ptu_file(path: str | Path) -> PTUPhotonData:
    """Read a PTU file or a test PTU-like NPZ photon stream.

    Real PTU support is experimental and requires an external reader. Test data
    can be supplied as an NPZ file containing ``microtime_ns`` and optional
    ``frame``, ``x``, ``y``, and ``macrotime_s`` arrays.
    """
    input_path = Path(path)
    if not input_path.exists():
        raise FileNotFoundError(input_path)

    npz_data = _read_npz_photon_data(input_path)
    if npz_data is not None:
        return npz_data

    try:
        return _read_with_tttrlib(input_path)
    except ImportError as exc:
        raise PTUProcessingError(
            "Raw PTU parsing is experimental and no supported PTU reader is installed. "
            "Install a compatible PTU reader or provide precomputed FLIM-derived CSV/TIFF outputs."
        ) from exc


def reconstruct_photon_count_image(
    photons: PTUPhotonData,
    *,
    image_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    """Reconstruct a frame-wise photon-count image when scanner information exists."""
    _require_scanner_columns(photons)
    y = np.asarray(photons.y, dtype=int)
    x = np.asarray(photons.x, dtype=int)
    frame = np.asarray(photons.frame, dtype=int)

    if image_shape is None:
        image_shape = (int(y.max()) + 1, int(x.max()) + 1)
    height, width = image_shape
    if height <= 0 or width <= 0:
        raise ValueError("image_shape must contain positive dimensions")
    if np.any(frame < 0) or np.any(y < 0) or np.any(x < 0):
        raise PTUProcessingError("PTU photon stream contains negative frame or pixel coordinates")
    if np.any(y >= height) or np.any(x >= width):
        raise PTUProcessingError("PTU photon coordinates exceed the requested image shape")

    image = np.zeros((int(frame.max()) + 1, height, width), dtype=np.uint32)
    np.add.at(image, (frame, y, x), 1)
    return image


def reconstruct_frame_time_series(photons: PTUPhotonData) -> pd.DataFrame:
    """Return photon counts per frame when frame information is available."""
    if photons.frame is None:
        raise PTUProcessingError("PTU file does not contain frame marker information for a time series")
    frame = np.asarray(photons.frame, dtype=int)
    frames, counts = np.unique(frame, return_counts=True)
    return pd.DataFrame({"frame": frames.astype(int), "photon_count": counts.astype(int)})


def load_roi_masks(paths: list[str | Path], image_shape: tuple[int, int]) -> dict[str, np.ndarray]:
    """Load ROI masks from ``.npy`` or ``.npz`` files."""
    masks: dict[str, np.ndarray] = {}
    for index, path in enumerate(paths, start=1):
        input_path = Path(path)
        loaded = np.load(input_path)
        try:
            if isinstance(loaded, np.lib.npyio.NpzFile):
                arrays = [np.asarray(loaded[key]) for key in loaded.files]
            else:
                arrays = [np.asarray(loaded)]
        finally:
            if isinstance(loaded, np.lib.npyio.NpzFile):
                loaded.close()

        for array_index, array in enumerate(arrays, start=1):
            mask = np.asarray(array, dtype=bool)
            if mask.ndim != 2 or mask.shape != image_shape:
                raise ValueError(f"ROI mask {input_path} must have shape {image_shape}; found {mask.shape}")
            if not np.any(mask):
                raise ValueError(f"ROI mask {input_path} does not contain any pixels")
            roi_id = input_path.stem if len(arrays) == 1 else f"{input_path.stem}_{array_index}"
            masks[roi_id if roi_id else f"ROI_{index}"] = mask
    return masks


def extract_roi_lifetime_traces(
    photons: PTUPhotonData,
    roi_masks: dict[str, np.ndarray],
    *,
    image_shape: tuple[int, int],
    frame_interval_s: float | None = None,
    bins: int = 128,
) -> pd.DataFrame:
    """Extract ROI decay fits per frame from photon stream data."""
    _require_scanner_columns(photons)
    if bins <= 1:
        raise ValueError("bins must be greater than 1")

    frame = np.asarray(photons.frame, dtype=int)
    x = np.asarray(photons.x, dtype=int)
    y = np.asarray(photons.y, dtype=int)
    microtime_ns = np.asarray(photons.microtime_ns, dtype=float)
    frame_ids = np.unique(frame)

    rows: list[dict[str, Any]] = []
    for roi_id, mask in roi_masks.items():
        if mask.shape != image_shape:
            raise ValueError(f"ROI {roi_id} has shape {mask.shape}; expected {image_shape}")
        in_roi = mask[y, x]
        for frame_id in frame_ids:
            selection = in_roi & (frame == frame_id)
            roi_microtimes = microtime_ns[selection]
            fit = fit_roi_decay(roi_microtimes, bins=bins)
            time_s = _frame_time_s(int(frame_id), photons, frame_interval_s)
            rows.append(
                {
                    "frame": int(frame_id),
                    "time_s": time_s,
                    "roi_id": roi_id,
                    "photon_count": int(roi_microtimes.size),
                    **fit,
                }
            )

    return pd.DataFrame.from_records(rows, columns=FLIM_TRACE_COLUMNS)


def fit_roi_decay(microtime_ns, *, bins: int = 128) -> dict[str, float]:
    """Fit monoexponential and biexponential models to one ROI decay."""
    values = np.asarray(microtime_ns, dtype=float)
    if values.size < 3 or np.nanmax(values) <= np.nanmin(values):
        return _empty_fit()

    counts, edges = np.histogram(values, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2.0
    valid = counts > 0
    if valid.sum() < 3:
        return _empty_fit()

    x = centers[valid]
    y = counts[valid].astype(float)
    mono = _fit_mono(x, y)
    bi = _fit_bi(x, y, mono["tau_mean_ns"])
    return {
        "tau_mean_ns": mono["tau_mean_ns"],
        "tau_fast_ns": bi["tau_fast_ns"],
        "tau_slow_ns": bi["tau_slow_ns"],
        "amp_fast": bi["amp_fast"],
        "amp_slow": bi["amp_slow"],
        "f_slow": bi["f_slow"],
        "chi_square": bi["chi_square"] if np.isfinite(bi["chi_square"]) else mono["chi_square"],
    }


def _fit_mono(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    amplitude0 = max(float(y.max()), 1.0)
    tau0 = max(float(np.average(x, weights=y)), 1e-6)
    offset0 = max(float(np.percentile(y, 5)), 0.0)
    try:
        params, _cov = curve_fit(
            _mono_model,
            x,
            y,
            p0=(amplitude0, tau0, offset0),
            bounds=([0.0, 1e-9, 0.0], [np.inf, np.inf, np.inf]),
            maxfev=10_000,
        )
        fitted = _mono_model(x, *params)
        return {
            "tau_mean_ns": float(params[1]),
            "chi_square": _reduced_chi_square(y, fitted, n_params=3),
        }
    except Exception:
        return {"tau_mean_ns": np.nan, "chi_square": np.nan}


def _fit_bi(x: np.ndarray, y: np.ndarray, tau_guess: float) -> dict[str, float]:
    amplitude0 = max(float(y.max()), 1.0)
    tau_guess = tau_guess if np.isfinite(tau_guess) and tau_guess > 0 else max(float(np.mean(x)), 1e-6)
    p0 = (amplitude0 * 0.7, tau_guess * 0.5, amplitude0 * 0.3, tau_guess * 2.0, 0.0)
    try:
        params, _cov = curve_fit(
            _bi_model,
            x,
            y,
            p0=p0,
            bounds=([0.0, 1e-9, 0.0, 1e-9, 0.0], [np.inf, np.inf, np.inf, np.inf, np.inf]),
            maxfev=20_000,
        )
        amp1, tau1, amp2, tau2, _offset = params
        if tau1 <= tau2:
            amp_fast, tau_fast, amp_slow, tau_slow = amp1, tau1, amp2, tau2
        else:
            amp_fast, tau_fast, amp_slow, tau_slow = amp2, tau2, amp1, tau1
        amp_total = amp_fast + amp_slow
        fitted = _bi_model(x, *params)
        return {
            "tau_fast_ns": float(tau_fast),
            "tau_slow_ns": float(tau_slow),
            "amp_fast": float(amp_fast),
            "amp_slow": float(amp_slow),
            "f_slow": float(amp_slow / amp_total) if amp_total > 0 else np.nan,
            "chi_square": _reduced_chi_square(y, fitted, n_params=5),
        }
    except Exception:
        return {
            "tau_fast_ns": np.nan,
            "tau_slow_ns": np.nan,
            "amp_fast": np.nan,
            "amp_slow": np.nan,
            "f_slow": np.nan,
            "chi_square": np.nan,
        }


def _mono_model(x, amplitude, tau, offset):
    return amplitude * np.exp(-x / tau) + offset


def _bi_model(x, amp_fast, tau_fast, amp_slow, tau_slow, offset):
    return amp_fast * np.exp(-x / tau_fast) + amp_slow * np.exp(-x / tau_slow) + offset


def _reduced_chi_square(observed: np.ndarray, fitted: np.ndarray, *, n_params: int) -> float:
    variance = np.maximum(fitted, 1.0)
    dof = max(1, observed.size - n_params)
    return float(np.sum((observed - fitted) ** 2 / variance) / dof)


def _empty_fit() -> dict[str, float]:
    return {
        "tau_mean_ns": np.nan,
        "tau_fast_ns": np.nan,
        "tau_slow_ns": np.nan,
        "amp_fast": np.nan,
        "amp_slow": np.nan,
        "f_slow": np.nan,
        "chi_square": np.nan,
    }


def _read_npz_photon_data(path: Path) -> PTUPhotonData | None:
    try:
        loaded = np.load(path)
    except Exception:
        return None
    if not isinstance(loaded, np.lib.npyio.NpzFile) or "microtime_ns" not in loaded.files:
        loaded.close()
        return None

    try:
        metadata = {}
        if "metadata_json" in loaded.files:
            try:
                metadata = json.loads(str(loaded["metadata_json"].item()))
            except Exception:
                metadata = {}

        return PTUPhotonData(
            microtime_ns=np.asarray(loaded["microtime_ns"], dtype=float),
            frame=_optional_array(loaded, "frame", dtype=int),
            x=_optional_array(loaded, "x", dtype=int),
            y=_optional_array(loaded, "y", dtype=int),
            macrotime_s=_optional_array(loaded, "macrotime_s", dtype=float),
            metadata={"reader": "npz_ptu_like_mock", **metadata},
        )
    finally:
        loaded.close()


def _read_with_tttrlib(path: Path) -> PTUPhotonData:
    try:
        import tttrlib  # type: ignore[import-not-found]
    except Exception as exc:
        raise ImportError("tttrlib is not installed") from exc

    try:
        tttr = tttrlib.TTTR(str(path), "PTU")
        microtime = np.asarray(tttr.get_micro_times(), dtype=float)
        macrotime = np.asarray(tttr.get_macro_times(), dtype=float)
    except Exception as exc:
        raise PTUProcessingError(f"Could not read PTU file with tttrlib: {exc}") from exc

    return PTUPhotonData(
        microtime_ns=microtime,
        macrotime_s=macrotime,
        metadata={"reader": "tttrlib", "note": "scanner/frame marker extraction is not implemented for this reader"},
    )


def _optional_array(loaded: np.lib.npyio.NpzFile, key: str, *, dtype) -> np.ndarray | None:
    if key not in loaded.files:
        return None
    return np.asarray(loaded[key], dtype=dtype)


def _require_scanner_columns(photons: PTUPhotonData) -> None:
    if photons.frame is None or photons.x is None or photons.y is None:
        raise PTUProcessingError(
            "PTU file does not contain enough scanner/frame marker information to reconstruct images. "
            "Required fields are frame, x, and y photon coordinates."
        )
    expected = photons.microtime_ns.size
    for name, values in {"frame": photons.frame, "x": photons.x, "y": photons.y}.items():
        if values is None or values.size != expected:
            raise PTUProcessingError(f"PTU {name} data length does not match photon microtime length")


def _try_reconstruct_frame_time_series(photons: PTUPhotonData) -> pd.DataFrame | None:
    try:
        return reconstruct_frame_time_series(photons)
    except PTUProcessingError:
        return None


def _whole_image_mask(image_shape: tuple[int, int]) -> dict[str, np.ndarray]:
    return {"ROI_1": np.ones(image_shape, dtype=bool)}


def _frame_time_s(frame_id: int, photons: PTUPhotonData, frame_interval_s: float | None) -> float:
    if frame_interval_s is not None:
        return float(frame_id * frame_interval_s)
    if photons.macrotime_s is not None and photons.frame is not None:
        frame_mask = np.asarray(photons.frame) == frame_id
        if np.any(frame_mask):
            return float(np.nanmin(np.asarray(photons.macrotime_s, dtype=float)[frame_mask]))
    return float(frame_id)


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _shape_from_args(values: list[int] | None) -> tuple[int, int] | None:
    if values is None:
        return None
    if len(values) != 2:
        raise ValueError("--image-shape requires HEIGHT WIDTH")
    return int(values[0]), int(values[1])


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Experimental ROI-level PTU processing for Calcium FLIM Imager.",
    )
    parser.add_argument("ptu", type=Path, help="PTU file, or PTU-like NPZ file for testing.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for CSV/JSON outputs.")
    parser.add_argument("--roi-mask", type=Path, action="append", default=[], help="ROI mask .npy/.npz file.")
    parser.add_argument("--image-shape", type=int, nargs=2, metavar=("HEIGHT", "WIDTH"))
    parser.add_argument("--frame-interval-s", type=float)
    parser.add_argument("--bins", type=int, default=128, help="Decay histogram bins for ROI fitting.")
    return parser


if __name__ == "__main__":
    main()
