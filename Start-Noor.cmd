@echo off
setlocal
cd /d "%~dp0"
set "PYTHONNOUSERSITE=1"
set "NOOR_OPEN_BROWSER=1"
set "PY=venv\Scripts\python.exe"
if not exist "%PY%" set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Please follow the Windows setup in README.md first.
  pause
  exit /b 1
)
echo Starting Noor-Al-Mushaf. Loading Arabic speech recognition may take a minute.
"%PY%" -u -m scripts.run_local
if errorlevel 1 pause
