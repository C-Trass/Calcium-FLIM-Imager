# Contributing

Thanks for helping test Calcium FLIM Imager. This is beta software, so clear bug reports and small, focused fixes are especially useful.

## Development Setup

Create a Python 3.11+ virtual environment and install the package in editable mode:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

On macOS or Linux:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

## Running Tests

```bash
pytest
```

Please add or update tests when changing loading, ROI extraction, plotting, thresholding, or export behavior.

## Reporting Bugs

When reporting a bug, include:

- Operating system and Python version.
- How you installed the package.
- The input type involved, such as TIFF stack, TIFF folder, or AVI.
- The steps needed to reproduce the issue.
- Any traceback or error message.

Do not attach raw microscopy data to public GitHub issues. If a data-specific issue needs an example, use a tiny synthetic file or discuss a private transfer route with the maintainers.
