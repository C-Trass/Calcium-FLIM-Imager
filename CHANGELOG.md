# Changelog

## 0.1.0-beta

Initial beta for early testing.

- Added napari GUI for loading and viewing calcium imaging movies.
- Added TIFF stack, TIFF folder, and AVI loading through a common `load_image` API.
- Added ROI trace extraction from napari Shapes layers.
- Added DataFrame output with raw intensity, optional background correction, and dF/F0.
- Added plotting in the dock widget with PNG export.
- Added CSV trace export.
- Added threshold preview tools for mean projection, max projection, selected frame, manual thresholding, and Otsu thresholding.
- Added experimental connected-component ROI creation from threshold masks.
- Added pytest coverage for loading, ROI extraction, plotting helpers, and thresholding helpers.

Not included in this beta:

- PTU parsing.
- FLIM lifetime fitting.
- Full Leica LIF workflows.
