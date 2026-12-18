@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
if errorlevel 1 (
    call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
)
set CUDA135="C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\nvcc.exe"
set PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\x64;%PATH%
cd /d H:\Strata\tools\ds4_to_qwen4_engram
%CUDA135% --version
%CUDA135% -std=c++20 -O3 -arch=sm_120 -Xcompiler "/std:c++20 /O2 /EHsc /W3 /wd4819" d4q4_vram_q8_kernel.cu -lcublas -o out_real\test_d4q4_cuda135.exe
if errorlevel 1 exit /b 1
out_real\test_d4q4_cuda135.exe > out_real\cuda135_cpp20_bench.txt
type out_real\cuda135_cpp20_bench.txt
