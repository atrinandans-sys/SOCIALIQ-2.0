@echo off
REM Starts the SOCIALIQ dashboard in your browser (http://localhost:8501)
cd /d "%~dp0"

if not exist ".venv\Scripts\activate.bat" (
    echo [ERROR] Virtual environment not found. Please run setup_windows.bat first.
    pause
    exit /b 1
)

call .venv\Scripts\activate.bat
echo Starting SOCIALIQ at http://localhost:8501  (press Ctrl+C in this window to stop)
streamlit run app.py
pause
