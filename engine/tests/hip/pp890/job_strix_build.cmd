@echo off
rem Strix Halo (gfx1151): unpack the source mirror, build the engine objects and the bench, run the correctness arms.  Own folder only.
set P=C:\strata-lanes\pp890-moe
set S=%P%\src
set E=%S%\tests\hip\pp890\env_strix.cmd
cd /d %P%
tar -xf ppmoe_src.tar -C src
if errorlevel 1 ( echo UNPACK-FAILED & exit /b 1 )
if not exist %P%\out\eng_s1\moe_fused_iq.o (
  call %S%\tests\hip\pp890\build_engine_objs.cmd %E% s1 > %P%\out\objs_s1.log 2>&1
  if errorlevel 1 ( powershell -NoProfile -Command "Get-Content %P%\out\objs_s1.log -Tail 60" & exit /b 1 )
  powershell -NoProfile -Command "Get-Content %P%\out\objs_s1.log -Tail 3"
)
call %S%\tests\hip\pp890\build_bench.cmd %E% bench_s1 s1 > %P%\out\bench_s1_build.log 2>&1
if errorlevel 1 ( powershell -NoProfile -Command "Get-Content %P%\out\bench_s1_build.log -Tail 80" & exit /b 1 )
powershell -NoProfile -Command "Get-Content %P%\out\bench_s1_build.log -Tail 3"
call %E%
set PATH=%R%\bin;%R%\lib;%PATH%
echo ==== engine arm: STRATA_PF_FUSED=1 (the Control's int8 route), synthetic weights, correctness only
set STRATA_PF_FUSED=1
%P%\out\bench_s1.exe --synthetic --iters 1 --only 4
echo ==== engine arm: STRATA_PF_FUSED=1 STRATA_PF_F16=2 (h11p)
set STRATA_PF_F16=2
%P%\out\bench_s1.exe --synthetic --iters 1 --only 4
echo ==== PP890 kernels (variants) + path A
set STRATA_PF_FUSED=
set STRATA_PF_F16=
%P%\out\bench_s1.exe --synthetic --iters 1 --only 3
