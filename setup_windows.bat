@echo off
REM ===========================================================
REM  SOCIALIQ - one-time setup for Windows
REM  Creates a virtual environment, installs dependencies and
REM  generates the synthetic sample datasets.
REM ===========================================================
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python was not found. Install Python 3.10+ from https://www.python.org/downloads/
    echo         and tick "Add python.exe to PATH" during installation.
    pause
    exit /b 1
)

echo [1/4] Creating virtual environment in .venv ...
python -m venv .venv || goto :error

echo [2/4] Activating environment and upgrading pip ...
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip || goto :error

echo [3/4] Installing dependencies from requirements.txt ...
pip install -r requirements.txt || goto :error

echo [4/4] Generating synthetic sample datasets ...
python scripts\generate_sample_data.py || goto :error

echo.
echo ===========================================================
echo  Setup complete!  Double-click run_windows.bat to start.
echo ===========================================================
pause
exit /b 0

:error
echo.
echo [ERROR] Setup failed. Scroll up to read the error message.
pause
exit /b 1
