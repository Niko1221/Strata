@echo off
rem Stradata launcher for Windows: `stradata ui` opens the in-terminal app. It finds a Python and hands over to stradata.py.
rem   1. %STRADATA_PYTHON% / %STRATA_PYTHON%           an explicit override
rem   2. <app>\python\python.exe                        a runtime beside the code
rem   3. %LOCALAPPDATA%\Strata\terminal\current\python  the Strata Terminal's bundled runtime
rem   4. py -3 / python on PATH, 3.10 or newer
setlocal
set "PYTHONUTF8=1"
set "HERE=%~dp0"
for %%I in ("%HERE%..") do set "APP=%%~fI"
if not exist "%APP%\stradata.py" goto incomplete
set "PY="
if defined STRADATA_PYTHON set "PY="%STRADATA_PYTHON%"" & goto run
if defined STRATA_PYTHON set "PY="%STRATA_PYTHON%"" & goto run
if exist "%APP%\python\python.exe" set "PY="%APP%\python\python.exe"" & goto bundled
set "SDATA=%LOCALAPPDATA%\Strata"
if defined STRATA_DATA_DIR set "SDATA=%STRATA_DATA_DIR%"
if exist "%SDATA%\terminal\current\python\python.exe" set "PY="%SDATA%\terminal\current\python\python.exe"" & goto bundled
py -3 -c "import sys, textual; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
if not errorlevel 1 set "PY=py -3" & goto run
python -c "import sys, textual; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
if not errorlevel 1 set "PY=python" & goto run
echo stradata: no Python with the packages Stradata needs was found. Run the one-line installer again, 1>&2
echo.          or set STRADATA_PYTHON to a Python 3.10 or newer with textual installed. 1>&2
exit /b 5

:bundled
set "PYTHONNOUSERSITE=1"
set "PYTHONHOME="
set "PYTHONPATH="
:run
%PY% "%APP%\stradata.py" %*
exit /b %errorlevel%

:incomplete
echo stradata: cannot find stradata.py beside "%HERE%"; the installation looks incomplete 1>&2
exit /b 5
