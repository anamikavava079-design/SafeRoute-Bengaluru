@echo off
REM Opens Live_Training_Demo.ipynb in Jupyter (needs the full install: setup.bat full).
cd /d "%~dp0"
if not exist ".venv\Scripts\jupyter.exe" (
  echo Jupyter not found. Run  setup.bat full  once in this folder, then try again.
  echo If you opened this from inside the ZIP, extract the ZIP first ^(right-click, Extract All^).
  pause
  exit /b 1
)
".venv\Scripts\jupyter.exe" notebook Live_Training_Demo.ipynb
