@echo off
rem Strix Halo (gfx1151), own folder: the engine objects with STRATA_HIP_GFX1150 + PP890_ALLOW_GFX1151 (this box stands in for the 890M for CORRECTNESS of the
rem experts_native branch and the native_supported / h11p_* wiring), then the engine arm with STRATA_PP890_MOE=1 on synthetic weights.
set P=C:\strata-lanes\pp890-moe
set S=%P%\src
set E=%S%\tests\hip\pp890\env_strix.cmd
cd /d %P%
tar -xf ppmoe_src.tar -C src
if errorlevel 1 ( echo UNPACK-FAILED & exit /b 1 )
call %S%\tests\hip\pp890\build_engine_objs.cmd %E% s2 > %P%\out\objs_s2.log 2>&1
if errorlevel 1 ( powershell -NoProfile -Command "Get-Content %P%\out\objs_s2.log -Tail 60" & exit /b 1 )
call %S%\tests\hip\pp890\build_bench.cmd %E% bench_s3 s2 > %P%\out\bench_s3_build.log 2>&1
if errorlevel 1 ( powershell -NoProfile -Command "Get-Content %P%\out\bench_s3_build.log -Tail 80" & exit /b 1 )
call %E%
set PATH=%R%\bin;%R%\lib;%PATH%
echo ==== engine arm, STRATA_PP890_MOE=1 (IQ3_S / IQ3_S through experts_native)
set STRATA_PP890_MOE=1
%P%\out\bench_s3.exe --synthetic --iters 3 --only 4
echo ==== engine arm, STRATA_PP890_MOE=1, FP16 down rows
%P%\out\bench_s3.exe --synthetic --iters 3 --only 4 --dm16 1
