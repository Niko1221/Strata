@echo off
rem Windows: double-click to open RigBench in the browser. Needs Python 3.9+ from python.org.
cd /d "%~dp0"
where py >nul 2>nul && (py -3 -m rigbench ui) || (python -m rigbench ui)
pause
