@echo off
REM Live training demo (needs the full install: setup.bat full).
REM 1) trains the MLP for 5 epochs live and saves its best epoch as a checkpoint
REM 2) loads that checkpoint and benchmarks it on the unseen test blocks
REM 3) benchmarks the stored best checkpoints of XGBoost, MLP and 1D-CNN
cd /d "%~dp0"
if not exist "src\10_train_checkpoint.py" (
  echo The project files were not found next to this file.
  echo If you opened it from inside the ZIP: right-click the ZIP, choose "Extract All",
  echo then double-click live_training_demo.bat inside the extracted folder.
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
  echo Python environment not found. Run  setup.bat full  once in this folder, then try again.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -c "import torch" 2>nul
if errorlevel 1 (
  echo PyTorch is not installed. Run  setup.bat full  once in this folder, then try again.
  pause
  exit /b 1
)
cd src
echo ============ 1) Live training: MLP, 5 epochs ============
"..\.venv\Scripts\python.exe" 10_train_checkpoint.py --model MLP --epochs 5 --out ..\outputs\checkpoints\live_MLP.pt
echo.
echo ============ 2) Benchmark the live checkpoint on unseen test data ============
"..\.venv\Scripts\python.exe" 11_benchmark_checkpoint.py --model MLP --ckpt ..\outputs\checkpoints\live_MLP.pt
echo.
echo ============ 3) Benchmark the stored best checkpoints ============
"..\.venv\Scripts\python.exe" 11_benchmark_checkpoint.py --model all
pause
