@echo off
rem PP890-MOE on the 890M mini PC (run under pplock): engine objects (gfx1150, STRATA_HIP_GFX1150), the bench linked with them, then
rem   1. path A (dequant + pf_gemm) and the PP890 kernel variants, real layer-5 tiles
rem   2. the engine's experts_native: the existing fused kernels (STRATA_KQP_STRIX=1 takes IQ3_S / IQ3_S; STRATA_PF_FUSED=1 alone does not), then STRATA_PP890_MOE=1
set P=C:\strata-lanes\gfx1150\pp\moe
set S=%P%\src
set E=%S%\tests\hip\pp890\env_minipc.cmd
set NO_UNSLOTH=1
set G=--gguf C:\strata-lanes\gfx1150\data\gsq\trunk40-GSQ-RCO-IQ3_S.gguf --gate 3075126080 --up 3193688896 --down 2958668608
cd /d %P%
if not exist %P%\out\eng_m1\moe_fused_iq.o (
  call %S%\tests\hip\pp890\build_engine_objs.cmd %E% m1 > %P%\out\objs_m1.log 2>&1
  if errorlevel 1 ( powershell -NoProfile -Command "Get-Content %P%\out\objs_m1.log -Tail 60" & exit /b 1 )
)
call %S%\tests\hip\pp890\build_bench.cmd %E% bench_m1 m1 > %P%\out\bench_m1_build.log 2>&1
if errorlevel 1 ( powershell -NoProfile -Command "Get-Content %P%\out\bench_m1_build.log -Tail 80" & exit /b 1 )
powershell -NoProfile -Command "Get-Content %P%\out\bench_m1_build.log -Tail 2"
call %E%
set PATH=%R%\bin;%R%\lib;%PATH%
echo ==== path A + the PP890 kernel variants
%P%\out\bench_m1.exe %G% --iters 4 --only 3
echo ==== engine experts_native, STRATA_PF_FUSED=1 (the Control env): IQ3_S / IQ3_S not covered
set STRATA_PF_FUSED=1
%P%\out\bench_m1.exe %G% --iters 4 --only 4
set STRATA_PF_FUSED=
echo ==== engine experts_native, STRATA_KQP_STRIX=1 (the existing fused FP16 kernels)
set STRATA_KQP_STRIX=1
%P%\out\bench_m1.exe %G% --iters 4 --only 4
set STRATA_KQP_STRIX=
echo ==== engine experts_native, STRATA_PP890_MOE=1
set STRATA_PP890_MOE=1
%P%\out\bench_m1.exe %G% --iters 4 --only 4
echo ==== engine experts_native, STRATA_PP890_MOE=1, FP16 down rows
%P%\out\bench_m1.exe %G% --iters 4 --only 4 --dm16 1
