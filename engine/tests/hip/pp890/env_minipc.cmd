@echo off
rem PP890-MOE tool environment: the 890M mini PC (lane tools).  Sets L R S OUT ARCH EXTRA_DEFS and the MSVC environment.
set L=C:\strata-lanes\gfx1150
set R=%L%\tc\rocm-venv\Lib\site-packages\_rocm_sdk_devel
set S=%L%\pp\moe\src
set OUT=%L%\pp\moe\out
set ARCH=gfx1150
set EXTRA_DEFS=-DSTRATA_HIP_GFX1150=1
call "%L%\tc\msvc\setup_x64.bat"
set PATH=%R%\bin;%R%\lib\llvm\bin;%PATH%
if not exist %OUT% mkdir %OUT%
