@echo off
rem Strix Halo (gfx1151), own folder only: the engine arms of the bench on synthetic weights (correctness; no timing claims from this box).
set P=C:\strata-lanes\pp890-moe
set S=%P%\src
set E=%S%\tests\hip\pp890\env_strix.cmd
cd /d %P%
call %E%
set PATH=%R%\bin;%R%\lib;%PATH%
echo ==== engine experts_native, STRATA_PF_FUSED=1
set STRATA_PF_FUSED=1
%P%\out\bench_s1.exe --synthetic --iters 2 --only 4
set STRATA_PF_FUSED=
echo ==== engine experts_native, STRATA_KQP_STRIX=1
set STRATA_KQP_STRIX=1
%P%\out\bench_s1.exe --synthetic --iters 2 --only 4
echo ==== engine experts_native, STRATA_KQP_STRIX=1 + FP16 down rows
%P%\out\bench_s1.exe --synthetic --iters 2 --only 4 --dm16 1
