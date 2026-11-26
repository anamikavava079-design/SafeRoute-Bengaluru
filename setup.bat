@echo off
REM One-time setup on a new laptop. Double-click this file (needs internet).
REM   setup.bat        -> packages for the app and tests (about 5 minutes)
REM   setup.bat full   -> also the training packages, incl. PyTorch (larger download)
cd /d "%~dp0"
echo ============================================
echo   SafeRoute Bengaluru - setup
echo ============================================
python --version >nul 2>&1
if errorlevel 1 (
  echo Python was not found.
  echo Install Python 3.11 or newer from https://www.python.org/downloads/
  echo and TICK "Add python.exe to PATH" during installation. Then run this again.
  pause
  exit /b 1
)
python -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)"
if errorlevel 1 (
  echo Python 3.11 or newer is needed. You have:
  python --version
  pause
  exit /b 1
)
REM Windows limits file paths to 260 characters; some packages have very deep file names,
REM so the project folder itself must have a short path.
python -c "import os, sys; p = os.path.abspath('.'); print('Project folder:', p, '(', len(p), 'characters )'); sys.exit(0 if len(p) <= 100 else 1)"
if errorlevel 1 (
  echo.
  echo The folder path is too long for Windows. Move this folder to a short location,
  echo for example  C:\SafeRoute_Bengaluru_Phase2  or  your Downloads folder,
  echo and double-click setup.bat again.
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
  echo Creating the virtual environment .venv ...
  python -m venv .venv
)
".venv\Scripts\python.exe" -m pip install --upgrade pip
if /i "%~1"=="full" (
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
) else (
  ".venv\Scripts\python.exe" -m pip install -r requirements-app.txt
)
if errorlevel 1 (
  echo.
  echo Package installation FAILED. Check the internet connection and run setup.bat again.
  pause
  exit /b 1
)
echo.
echo Setup finished. Double-click run_app.bat to start the app.
pause
