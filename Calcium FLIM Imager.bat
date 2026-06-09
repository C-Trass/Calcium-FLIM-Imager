@echo off
cd /d "%~dp0"

set "PYTHONPATH=%CD%\src;%PYTHONPATH%"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m calcium_flim_imager.app
    if not errorlevel 1 goto done
)

echo.
echo The local virtual environment did not start. Recreate it in this GitHub folder with:
echo py -3.11 -m venv .venv
echo .\.venv\Scripts\python.exe -m pip install --upgrade pip
echo .\.venv\Scripts\python.exe -m pip install -e ".[dev]"
echo.

:done

pause
