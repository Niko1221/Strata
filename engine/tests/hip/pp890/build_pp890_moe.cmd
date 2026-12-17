@echo off
rem PP890-MOE microbench build (mini PC, lane tools).  usage: build_pp890_moe.cmd <exe name> [extra clang flags, e.g. -DGRID_PER_WGP=3]
rem Source tree = C:\strata-lanes\gfx1150\pp\moe\src (a partial mirror of engine/: tests\hip\pp890, src\prefill, include\strata\kernels).
set L=C:\strata-lanes\gfx1150
set R=%L%\tc\rocm-venv\Lib\site-packages\_rocm_sdk_devel
set S=%L%\pp\moe\src
set OUT=%L%\pp\moe\out
call "%L%\tc\msvc\setup_x64.bat"
set PATH=%R%\bin;%R%\lib\llvm\bin;%PATH%
mkdir %OUT% 2>nul
set NAME=%1
shift
set XF=%1 %2 %3 %4 %5 %6 %7 %8
"%R%\lib\llvm\bin\clang++.exe" -x hip --offload-arch=gfx1150 --rocm-path=%R% --rocm-device-lib-path=%R%/lib/llvm/amdgcn/bitcode -O3 -std=c++20 -I%R%\include -I%S%\include -D__HIP_PLATFORM_AMD__ -DSTRATA_USE_HIP -DSTRATA_WMMA_GFX11 %XF% -Wno-unused-command-line-argument %S%\tests\hip\pp890\pp890_moe_bench.cpp %S%\src\prefill\wmma_gemm.cu -o %OUT%\%NAME%.exe -L%R%\lib -lamdhip64 -lrocblas
if errorlevel 1 exit /b 1
echo BUILD-OK %NAME%
