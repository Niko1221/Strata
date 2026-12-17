@echo off
rem PP890-MOE: compile the engine's own fused-expert translation units (the strata_pf_own library: moe_fused.cu, moe_fused_iq.cu, moe_f16_kq.cu, moe_p1a.cu,
rem moe_helpers.cu + the three *_absent.cpp) for the bench's reference arm, with the q4_lite geometry and the flags the HIP build gives them.
rem usage: build_engine_objs.cmd <full path of env_strix.cmd / env_minipc.cmd> <tag>        objects: %OUT%\eng_<tag>\*.o
call %1
if errorlevel 1 exit /b 1
set TAG=%2
set EO=%OUT%\eng_%TAG%
mkdir %EO% 2>nul
set CF=-x hip --offload-arch=%ARCH% --rocm-path=%R% --rocm-device-lib-path=%R%/lib/llvm/amdgcn/bitcode -O3 -std=c++20 -D__HIP_PLATFORM_AMD__ -DSTRATA_USE_HIP=1 -DSTRATA_WMMA_GFX11=1 %EXTRA_DEFS% -DSTRATA_Q4_OPT=1 -DSTRATA_WITH_LOOP=1 -DSTRATA_Q4_PLE_BATCH_BUILD=1 -DSTRATA_HALO_Q4_BUILD=1 -DSTRATA_HAVE_Q4S=1 -DSTRATA_KV_FP8=1 -DGGML_USE_HIP=1 -I%S%\tests\hip\pp890\geo -I%S%\include\strata\hip_compat -I%S%\include -I%S%\third_party\ggml -I%R%\include -Wno-unused-command-line-argument -Wno-everything
set FORCE=-include %S%\include\strata\hip_compat\cuda_runtime.h
for %%F in (moe_fused moe_fused_iq moe_f16_kq moe_p1a moe_helpers) do (
  echo compiling %%F.cu
  clang++ %CF% %FORCE% -c %S%\src\prefill\%%F.cu -o %EO%\%%F.o
  if errorlevel 1 ( echo ENGINE-OBJ-FAILED %%F & exit /b 1 )
)
for %%F in (mmq_absent moe_fp4_tc_absent moe_fp8_mxf_tc_absent) do (
  echo compiling %%F.cpp
  clang++ %CF% %FORCE% -c %S%\src\prefill\%%F.cpp -o %EO%\%%F.o
  if errorlevel 1 ( echo ENGINE-OBJ-FAILED %%F & exit /b 1 )
)
echo ENGINE-OBJS-OK %TAG%
