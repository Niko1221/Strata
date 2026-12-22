@echo off
rem Build patched nemochonk (ncx) for RTX 4060 Ti (sm_89) on Windows.
rem Run from the folder that contains Strata\ and nemochonk-cvec.patch.
setlocal
if not exist Strata\engine\src\nemochonk\CMakeLists.txt (
  echo Cloning official Strata...
  git clone https://github.com/Niko1221/Strata.git || exit /b 1
)
cd Strata
git apply --check ..\nemochonk-cvec.patch 2>nul && git apply ..\nemochonk-cvec.patch && echo Patch applied.
cmake -S engine\src\nemochonk -B build-nc -DCMAKE_CUDA_ARCHITECTURES=89 || exit /b 1
cmake --build build-nc --config Release --target ncx nc_unit_test || exit /b 1
echo.
echo Built: Strata\build-nc\Release\ncx.exe
echo Test : Strata\build-nc\Release\nc_unit_test.exe
endlocal
