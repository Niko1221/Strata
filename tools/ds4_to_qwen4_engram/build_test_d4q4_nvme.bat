@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
if errorlevel 1 call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
cl /nologo /std:c++20 /O2 /W4 /EHsc /I"H:\Strata\tools\ds4_to_qwen4_engram" ^
  "H:\Strata\tools\ds4_to_qwen4_engram\test_d4q4_nvme_cache.cpp" ^
  /Fe:"H:\Strata\tools\ds4_to_qwen4_engram\out_real\test_d4q4_nvme_cache.exe" ^
  /Fo:"H:\Strata\tools\ds4_to_qwen4_engram\out_real\test_d4q4_nvme_cache.obj"
if errorlevel 1 exit /b %errorlevel%
"H:\Strata\tools\ds4_to_qwen4_engram\out_real\test_d4q4_nvme_cache.exe"
