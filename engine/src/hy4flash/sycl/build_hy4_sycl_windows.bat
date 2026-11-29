@echo off
rem Build strata-hy4-sycl (Hy4-Flash's SYCL engine) on Windows with icx.
rem
rem The Linux path is build_hy4_sycl.sh (g++ for the host parts, icpx for the SYCL ones, oneMKL optional). This one
rem compiles everything in a single icx invocation with the vendored zstd-dec instead of libzstd, and no oneMKL: the
rem engine runs its non-MKL path on this card.
rem
rem Two Windows specifics: NOMINMAX (Windows' min/max macros otherwise break sycl::max/std::max in the kernels), and
rem /DZSTD_DISABLE_ASM=1 for the vendored decompressor.
rem
rem usage: build_hy4_sycl_windows.bat [bmg^|fat]   (default bmg: bmg_g21 + bmg_g31 + SPIR-V)
setlocal
set "ROOT=%~dp0..\..\..\..\"
set "MODE=%~1"
if "%MODE%"=="" set "MODE=bmg"

if /i "%MODE%"=="bmg" (
  set "TARGETS=intel_gpu_bmg_g21,intel_gpu_bmg_g31,spir64"
  set "DEFS=-DHY4S_DISABLE_SG8 -DHY4S_ENABLE_SG16_XMX"
) else if /i "%MODE%"=="fat" (
  set "TARGETS=intel_gpu_acm_g10,spir64"
  set "DEFS="
) else (
  echo usage: build_hy4_sycl_windows.bat [bmg^|fat]
  exit /b 2
)

call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" intel64 >nul 2>&1
if errorlevel 1 (
  echo Intel oneAPI is not installed where this script expects it.
  exit /b 1
)

cd /d "%ROOT%"
if not exist build-hy4-win mkdir build-hy4-win

> build-hy4-win\build.rsp echo /nologo
>> build-hy4-win\build.rsp echo /fsycl /O2 /Qstd:c++17 /EHsc /MD /DWIN32 /D_WINDOWS /DNOMINMAX /DWIN32_LEAN_AND_MEAN
>> build-hy4-win\build.rsp echo -fiopenmp -fsycl-targets=%TARGETS% %DEFS% -DZSTD_DISABLE_ASM=1
>> build-hy4-win\build.rsp echo -Iengine/include -Iengine/src/hy4flash/sycl -Iengine/src/hy4flash/run
>> build-hy4-win\build.rsp echo -Iengine/third_party/stb -Iengine/third_party/zstd-dec
>> build-hy4-win\build.rsp echo engine\src\artifact\strata_reader.cpp
>> build-hy4-win\build.rsp echo engine\src\quant\sk_codecs.cpp
>> build-hy4-win\build.rsp echo engine\src\ngram\hy4_engram_reader.cpp
>> build-hy4-win\build.rsp echo engine\src\hy4flash\run\hy4_engram.cpp
>> build-hy4-win\build.rsp echo engine\src\hy4flash\run\hy4_cpu_experts.cpp
>> build-hy4-win\build.rsp echo engine\src\hy4flash\run\hy4_cpu_k512.cpp
>> build-hy4-win\build.rsp echo engine\src\hy4flash\sycl\sy_main.cpp
>> build-hy4-win\build.rsp echo engine\src\hy4flash\sycl\sy_mla.cpp
>> build-hy4-win\build.rsp echo engine\src\hy4flash\sycl\sy_gpuexp.cpp
for /r "engine\third_party\zstd-dec" %%f in (*.c) do >> build-hy4-win\build.rsp echo %%f
>> build-hy4-win\build.rsp echo /Fe:build-hy4-win\strata-hy4-sycl.exe

icx @build-hy4-win\build.rsp
if errorlevel 1 exit /b 1
echo built build-hy4-win\strata-hy4-sycl.exe
