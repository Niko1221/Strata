@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
if errorlevel 1 (
    call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
)
cd /d H:\Strata\tools\ds4_to_qwen4_engram
cl /nologo /std:c++20 /O2 /W4 /EHsc test_d4q4_online_residual.cpp /Fe:out_real\test_d4q4_online_residual.exe
if errorlevel 1 exit /b 1
out_real\test_d4q4_online_residual.exe > out_real\online_residual_bench.txt
type out_real\online_residual_bench.txt
