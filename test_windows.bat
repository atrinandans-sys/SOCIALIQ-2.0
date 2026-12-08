@echo off
REM Runs the automated test suite (module tests + Streamlit page smoke tests)
cd /d "%~dp0"
if not exist ".venv\Scripts\activate.bat" (
    echo [ERROR] Please run setup_windows.bat first.
    pause
    exit /b 1
)
call .venv\Scripts\activate.bat
python -m pytest -v
pause
