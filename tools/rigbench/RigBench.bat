@echo off
rem Windows: double-click to open the RigBench desktop app from this folder. The first start sets up
rem a private Python environment in %USERPROFILE%\RigBench\venv with pywebview and keyring.
cd /d "%~dp0"
set "VENV=%USERPROFILE%\RigBench\venv"
if not exist "%VENV%\Scripts\pythonw.exe" (
  echo First start: setting up RigBench, a minute...
  py -3 -m venv "%VENV%" 2>nul || python -m venv "%VENV%"
  "%VENV%\Scripts\python.exe" -m pip install -q pywebview keyring || (echo Setup failed. & pause & exit /b 1)
)
start "" "%VENV%\Scripts\pythonw.exe" -m rigbench app
