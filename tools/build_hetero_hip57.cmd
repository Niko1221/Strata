@echo off
setlocal EnableDelayedExpansion

if not defined ROCM_CLANG_ROOT goto :missing_env
if not defined HIP57_SDK_ROOT goto :missing_env
if not exist "%ROCM_CLANG_ROOT%\lib\llvm\bin\clang++.exe" (
  echo Error: clang++.exe not found under "%ROCM_CLANG_ROOT%\lib\llvm\bin"
  exit /b 1
)
if not exist "%HIP57_SDK_ROOT%\include" (
  echo Error: HIP 5.7 include directory not found under "%HIP57_SDK_ROOT%"
  exit /b 1
)

for %%I in ("%~dp0..") do set "REPO_ROOT=%%~fI"
if not defined BUILD_DIR set "BUILD_DIR=%REPO_ROOT%\build-hetero-hip57"
if not defined STRATA_GEOMETRY set "STRATA_GEOMETRY=q4_lite"
if not defined STRATA_HIP_ARCHS set "STRATA_HIP_ARCHS=gfx906;gfx1030"
if not defined BUILD_JOBS set "BUILD_JOBS=4"
if not defined CMAKE_TARGET set "CMAKE_TARGET=strata"

set "LLVM_F=%ROCM_CLANG_ROOT:\=/%"
set "SDK_F=%HIP57_SDK_ROOT:\=/%"
set "SRC_F=%REPO_ROOT:\=/%/engine"
set "BLD_F=%BUILD_DIR:\=/%"

set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" (
  echo Error: vswhere.exe not found at "%VSWHERE%"
  exit /b 1
)
set "VS="
for /f "delims=" %%V in ('"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath') do set "VS=%%V"
if not defined VS (
  echo Error: Visual Studio C++ x64 build tools not found
  exit /b 1
)
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1

set "HIP_PLATFORM=amd"
set "HIP_PATH=%HIP57_SDK_ROOT%"
set "ROCM_PATH=%HIP57_SDK_ROOT%"
set "HIP_DEVICE_LIB_PATH=%ROCM_CLANG_ROOT%\lib\llvm\amdgcn\bitcode"
set "PATH=%HIP57_SDK_ROOT%\bin;%PATH%"

if /i "%~1"=="build" goto :build

cmake --fresh -G Ninja -S "%SRC_F%" -B "%BLD_F%" ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 ^
  -DSTRATA_ENABLE_HIP=ON ^
  -DSTRATA_ENABLE_CUDA=OFF ^
  -DSTRATA_HIP_GFX906=OFF ^
  -DSTRATA_NATIVE_EXPERTS=ON ^
  -DSTRATA_PORTABLE=ON ^
  -DSTRATA_BUILD_TESTS=OFF ^
  -DSTRATA_BUILD_SPLIT=OFF ^
  -DSTRATA_BUILD_INKLING=OFF ^
  -DSTRATA_BUILD_INKLING2=OFF ^
  -DSTRATA_GEOMETRY=%STRATA_GEOMETRY% ^
  "-DCMAKE_HIP_ARCHITECTURES=%STRATA_HIP_ARCHS%" ^
  "-DCMAKE_C_COMPILER=%LLVM_F%/lib/llvm/bin/clang.exe" ^
  "-DCMAKE_CXX_COMPILER=%LLVM_F%/lib/llvm/bin/clang++.exe" ^
  "-DCMAKE_HIP_COMPILER=%LLVM_F%/lib/llvm/bin/clang++.exe" ^
  "-DCMAKE_HIP_COMPILER_ROCM_ROOT=%SDK_F%" ^
  "-DCMAKE_PREFIX_PATH=%SDK_F%" ^
  "-DCMAKE_HIP_COMPILER_ID_FLAGS=--rocm-path=%SDK_F% --rocm-device-lib-path=%LLVM_F%/lib/llvm/amdgcn/bitcode -mcode-object-version=4" ^
  "-DCMAKE_HIP_FLAGS=--rocm-path=%SDK_F% --rocm-device-lib-path=%LLVM_F%/lib/llvm/amdgcn/bitcode -mcode-object-version=4 -include %SRC_F%/include/strata/hip_compat/hip57_clang_compat.hpp -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH" ^
  "-DCMAKE_CXX_FLAGS=-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH" || exit /b 1

if /i "%~1"=="configure" exit /b 0

:build
cmake --build "%BLD_F%" --target %CMAKE_TARGET% -j %BUILD_JOBS% || exit /b 1
echo BUILD_SUCCESS: %BLD_F%
exit /b 0

:missing_env
echo Usage: set ROCM_CLANG_ROOT and HIP57_SDK_ROOT before running %~nx0
echo   ROCM_CLANG_ROOT : directory containing lib\llvm\bin\clang++.exe ^(e.g. ROCm devel package^)
echo   HIP57_SDK_ROOT  : directory containing Windows HIP 5.7 SDK ^(include\, lib\cmake\, amdgcn\bitcode\^)
echo Optional overrides: BUILD_DIR, STRATA_GEOMETRY ^(default q4_lite^), STRATA_HIP_ARCHS ^(default gfx906;gfx1030^), CMAKE_TARGET ^(default strata^), BUILD_JOBS
exit /b 1
