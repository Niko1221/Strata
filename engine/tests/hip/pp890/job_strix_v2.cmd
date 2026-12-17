@echo off
rem Strix Halo (gfx1151), own folder: unpack, rebuild the bench (engine objects kept), variants + the engine's KQP arm on synthetic weights.
set P=C:\strata-lanes\pp890-moe
set S=%P%\src
set E=%S%\tests\hip\pp890\env_strix.cmd
cd /d %P%
tar -xf ppmoe_src.tar -C src
if errorlevel 1 ( echo UNPACK-FAILED & exit /b 1 )
call %S%\tests\hip\pp890\build_bench.cmd %E% bench_s2 s1 > %P%\out\bench_s2_build.log 2>&1
if errorlevel 1 ( powershell -NoProfile -Command "Get-Content %P%\out\bench_s2_build.log -Tail 80" & exit /b 1 )
call %E%
set PATH=%R%\bin;%R%\lib;%PATH%
set STRATA_KQP_STRIX=1
%P%\out\bench_s2.exe --synthetic --iters 4 --only 6
