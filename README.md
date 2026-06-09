# Calcium FLIM Imager

Calcium FLIM Imager is a Python 3.11+ napari GUI for beta-stage analysis of calcium imaging movies from iPSC-derived cardiomyocytes stained with Oregon Green Bapta-1 AM.

The current goal is practical image loading, visualisation, ROI drawing, fluorescence trace extraction, repeat-window averaging, beat-rate analysis, plotting, threshold preview, and CSV export. It is intentionally not a complete FLIM analysis package yet.

## Beta Status

This project is at `0.1.0-beta`. It is ready for early testing on small datasets and synthetic examples, but the file-loading and ROI workflows should still be treated as beta software. Please keep independent copies of your microscopy data and check exported traces against known examples before using the results for analysis decisions.

## Supported Inputs

- Single TIFF files containing a time stack.
- Folders of sequential TIFF files, sorted naturally by filename.
- AVI movies loaded through `imageio`.

By default, loaded image data is converted internally to a NumPy array with shape `(T, Y, X)`. Optional Dask lazy loading can be enabled for TIFF folders.

## Not Yet Supported

- PicoQuant PTU parsing.
- FLIM lifetime fitting.
- Full Leica LIF workflows.
- Automatic use of threshold masks as analysis ROIs.

Precomputed FLIM-derived outputs are supported separately from raw PTU parsing.

## Installation

Create and activate a virtual environment with Python 3.11 or newer.

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

macOS or Linux:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

## Launch

```bash
calcium-flim-imager
```

## Basic Workflow

1. Click **Load image stack** and choose a TIFF stack, an AVI file, or a folder of sequential TIFF images.
2. Set the frame interval in milliseconds. The default is `20 ms`.
3. Draw one or more cell ROIs in the `ROIs` Shapes layer, or set **Number of ROIs to create**, **ROI width**, and **ROI height**, then click **Create movable ROIs**. By default, this replaces old ROIs; untick **Replace existing ROIs** if you want to append more. Use **Clear ROIs** to reset the ROI layer. On-screen ROI labels are shown in the same order used for exported `roi_id` values.
4. Optionally draw one background region in the `Background ROI` Shapes layer.
5. Optionally use the projection and threshold controls to preview a mean projection, max projection, or selected frame. Threshold masks are displayed in the `Threshold mask` layer and are not used as ROIs automatically.
6. Optionally set **Number of ROIs to create**, then click **Experimental: Create ROIs from mask** to create rectangular ROIs from connected components in the current threshold mask.
7. Click **Extract ROI traces**.
8. Use the plot selector to view raw mean intensity, background-corrected intensity, or dF/F0.
9. Click **Save Plot** to export the current plot as PNG.
10. Click **Export traces to CSV** to save the extracted traces.

The exported trace CSV includes one row per frame per ROI, with columns such as `frame`, `time_s`, `roi_id`, `mean_intensity`, `area_pixels`, and `dff`. When a background ROI is used, `background_mean` and `background_corrected_mean` are also included.

## Repeat Averaging And Beat Rate

After extracting ROI traces, use the repeat-analysis controls in the dock widget:

1. Set **Repeat window** to the repeat duration, such as `5.0 s`.
2. Choose the signal to analyse: raw mean intensity, background-corrected intensity, or dF/F0.
3. Click **Create repeat average** to split each ROI trace into repeated windows and plot individual repeats overlaid with the mean calcium transient.
4. Click **Detect peaks / beat rate** to mark detected peaks and troughs on the original trace and calculate beat-rate summaries.
5. Export repeat traces, average curves, and beat-rate summaries with the dedicated CSV buttons.

For example, a 100-second recording at 200 fps with a 5-second repeat window produces 20 repeat windows per ROI when partial final windows are dropped.

## Precomputed FLIM-Derived Outputs

Raw PicoQuant PTU parsing and FLIM lifetime fitting are not implemented yet. The app can load outputs that have already been fitted or derived elsewhere.

Supported derived lifetime map TIFF stacks:

- `tau_mean`
- `tau_fast`
- `tau_slow`
- `f_slow`
- `photon_count`
- `chi_square`

Supported ROI lifetime trace CSV columns include:

- `frame`
- `time_s`
- `roi_id`
- `photon_count`
- `tau_mean_ns`
- `tau_fast_ns`
- `tau_slow_ns`
- `amp_fast`
- `amp_slow`
- `f_slow`
- `chi_square`

Use **Load derived FLIM trace CSV** to load precomputed ROI lifetime traces. The plot and analysis selectors can then show `tau_mean_ns`, `tau_fast_ns`, `tau_slow_ns`, `f_slow`, and `photon_count`. The existing repeat-window averaging and beat-rate tools can be reused with those FLIM-derived trace columns.

## Experimental PTU Processing CLI

An experimental command-line PTU workflow is available separately from the GUI:

```bash
calcium-flim-process-ptu movie.ptu --output-dir results/ptu_run --roi-mask roi_mask.npy --image-shape 512 512 --frame-interval-s 0.005
```

This first version is ROI-level only. It does not do full pixelwise FLIM fitting, and it is not required for launching or using the main napari imager.

The workflow attempts to:

- read a PTU photon stream through an optional external PTU reader when available,
- reconstruct photon-count images when frame, x, and y scanner information is available,
- export frame-wise photon counts when frame markers are available,
- extract ROI decay histograms from supplied `.npy` or `.npz` masks,
- fit monoexponential and biexponential ROI-level decays,
- export `roi_lifetime_traces.csv`, optional `photon_count_timeseries.csv`, and `metadata.json`.

If the PTU file does not contain enough scanner/frame marker information to reconstruct images, the command reports a clear error instead of silently producing invalid results. For many beta users, the recommended path is still to load precomputed FLIM-derived CSV or TIFF outputs into the GUI.

## Performance

The default numerical backend is NumPy. This is the recommended beta-testing mode and is used by **Auto (NumPy)** and **NumPy** in the backend selector.

Performance logging can be enabled in the GUI with **Performance logging** or before launch with:

```bash
set CALCIUM_FLIM_IMAGER_PERFORMANCE=1
```

On Windows PowerShell:

```powershell
$env:CALCIUM_FLIM_IMAGER_PERFORMANCE = "1"
calcium-flim-imager
```

Timing logs are printed with labels such as image loading, ROI mask creation, ROI trace extraction, thresholding, repeat averaging, peak detection, and plotting.

TIFF folder lazy loading is optional and uses Dask when installed:

```bash
python -m pip install -e ".[lazy]"
```

Enable **Lazy TIFF folders** in the GUI before loading a TIFF folder. If Dask is not installed, the app falls back to eager NumPy loading and reports that fallback in the status text.

Optional Numba CPU acceleration is listed as a future profiling target:

```bash
python -m pip install -e ".[cpu]"
```

No GUI code is JIT compiled. Numba should only be used for isolated numerical functions if profiling shows a clear benefit.

Experimental CuPy GPU support is available through the backend selector:

```bash
python -m pip install -e ".[gpu]"
```

GPU acceleration is not required. If **CuPy GPU (experimental)** is selected but CuPy is unavailable, the app shows a warning and falls back to NumPy. GPU work is limited to operations likely to benefit, such as large-stack projection, thresholding, and ROI trace extraction; CSV exports remain CPU-side pandas/NumPy data.

The benchmark script uses synthetic data and does not add large files to the repository:

```bash
python benchmarks/benchmark_performance.py --quick
python benchmarks/benchmark_performance.py --backend numpy
```

## Data Privacy And Repository Hygiene

Do not commit raw microscopy data to GitHub. Files such as `*.ptu`, `*.lif`, `*.tif`, `*.tiff`, `*.avi`, and `*.mp4` are ignored by `.gitignore`, along with local output folders such as `exports/`, `results/`, `test_data/`, and `example_data/`.

## Developer Notes

The common image-loading API is:

```python
from calcium_flim_imager.loading import load_image

data, metadata = load_image("movie.tif")
```

The DataFrame-based ROI extraction API is:

```python
from calcium_flim_imager.roi import extract_traces

traces = extract_traces(
    data,
    rois,
    frame_interval_ms=20.0,
    background_roi=None,
    f0_method="percentile",
)
```

The repeat-window analysis API is:

```python
from calcium_flim_imager.analysis.repeat_analysis import (
    average_repeats,
    chunk_trace_windows,
    detect_calcium_events,
    summarise_beat_rate,
)

repeat_df = chunk_trace_windows(traces, window_s=5.0, signal_column="dff")
average_df = average_repeats(repeat_df)
events_df = detect_calcium_events(traces, signal_column="dff")
beat_rate_df = summarise_beat_rate(events_df)
```

Run tests with:

```bash
pytest
```

The project is split into small modules so that future Leica LIF and PicoQuant PTU support can be added without changing the ROI extraction layer:

- `calcium_flim_imager.loading`: TIFF, TIFF-folder, and AVI loading.
- `calcium_flim_imager.flim.derived_loader`: precomputed FLIM-derived TIFF maps and ROI lifetime trace CSV loading.
- `calcium_flim_imager.flim.ptu_processing`: experimental command-line PTU ROI processing.
- `calcium_flim_imager.roi`: ROI masks and fluorescence trace extraction.
- `calcium_flim_imager.export`: CSV export.
- `calcium_flim_imager.plotting`: Matplotlib trace plotting.
- `calcium_flim_imager.thresholding`: projection, threshold preview, and connected-component helpers.
- `calcium_flim_imager.analysis.repeat_analysis`: repeat-window averaging and beat-rate analysis.
- `calcium_flim_imager.gui`: napari dock widget.
