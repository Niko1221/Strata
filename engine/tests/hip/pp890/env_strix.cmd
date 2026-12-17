@echo off
rem PP890-MOE tool environment: the Strix Halo box (gfx1151), only C:\strata-lanes\pp890-moe (own folder); the HIP toolkit and the portable MSVC of
rem C:\strata-lanes\hip-e28 are used read-only.  Compile + correctness only: no timing claims from this box.
set TK=C:\strata-lanes\hip-e28
set R=%TK%\rocm-venv\Lib\site-packages\_rocm_sdk_devel
set S=C:\strata-lanes\pp890-moe\src
set OUT=C:\strata-lanes\pp890-moe\out
set ARCH=gfx1151
set EXTRA_DEFS=-DSTRATA_HIP_GFX1150=1 -DPP890_ALLOW_GFX1151=1
set V=%TK%\msvc\VC\Tools\MSVC\14.44.35207
set K=%TK%\msvc\WinKits\10
set KV=10.0.26100.0
set INCLUDE=%V%\include;%K%\Include\%KV%\ucrt;%K%\Include\%KV%\um;%K%\Include\%KV%\shared
set LIB=%V%\lib\x64;%K%\Lib\%KV%\ucrt\x64;%K%\Lib\%KV%\um\x64
set PATH=%R%\bin;%R%\lib\llvm\bin;%V%\bin\Hostx64\x64;%PATH%
if not exist %OUT% mkdir %OUT%
