@echo off
chcp 65001 >nul
setlocal
for /f "usebackq tokens=*" %%i in (`"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR (
  echo VS_NOT_FOUND
  exit /b 1
)
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /nologo /std:c++20 /O2 /W4 /EHsc /Fo:H:\Strata\tools\ds4_to_qwen4_engram\out_real\test_d4q4_loader.obj /Fe:H:\Strata\tools\ds4_to_qwen4_engram\out_real\test_d4q4_loader.exe H:\Strata\tools\ds4_to_qwen4_engram\test_d4q4_loader.cpp
if errorlevel 1 exit /b 1
H:\Strata\tools\ds4_to_qwen4_engram\out_real\test_d4q4_loader.exe H:\Strata\tools\ds4_to_qwen4_engram\out_real\ds4_to_qwen4_ple_distill.d4q4
