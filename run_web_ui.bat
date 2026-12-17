@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Virtual environment not found at .venv\Scripts\python.exe
    pause
    exit /b 1
)
echo Starting Pothole Detection Web UI on http://127.0.0.1:5000 ...
start /b "" cmd /c "timeout /t 3 /nobreak >nul & start "" http://127.0.0.1:5000"
".venv\Scripts\python.exe" app.py
pause
