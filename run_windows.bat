@echo off
setlocal
cd /d "%~dp0"

where py >nul 2>nul
if errorlevel 1 (
    echo Python launcher was not found.
    echo Install 64-bit Python 3.11 or newer from https://www.python.org/downloads/
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo Creating the Python virtual environment...
    py -3 -m venv .venv
    if errorlevel 1 goto :failed
)

echo Installing required packages...
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto :failed
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto :failed

echo Checking the face models (downloads only what is missing)...
".venv\Scripts\python.exe" download_model.py
if errorlevel 1 goto :failed

echo Starting PrivacyGuard AI...
".venv\Scripts\python.exe" main.py
goto :end

:failed
echo.
echo Setup did not complete. Read the Troubleshooting section in README.md.
pause
exit /b 1

:end
endlocal

