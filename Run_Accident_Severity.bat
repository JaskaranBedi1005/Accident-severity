@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Complete the Python environment setup in README.md first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m streamlit run app.py
pause
