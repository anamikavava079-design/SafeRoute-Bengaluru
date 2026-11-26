@echo off
REM Starts the SafeRoute Bengaluru app. The browser opens at http://localhost:8501
cd /d "%~dp0"
if not exist ".venv\Scripts\streamlit.exe" (
  echo The environment is not set up yet. Double-click setup.bat first.
  pause
  exit /b 1
)
echo Starting SafeRoute Bengaluru ... (first load takes 30-60 seconds)
".venv\Scripts\streamlit.exe" run app.py
pause
